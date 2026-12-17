import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { groupNotices, isUsedRetry, rowWarnings } from "./notices.ts";
import { emptyOptions } from "./options.ts";
import { batchRequestView, publicSettings, ranApart, requestView, sharedRun, wrapUnits } from "./request.ts";

const rich = { ...emptyOptions(), preset: "rich", llm: true, alt: true, desc: true, screenshot: true, ocr: false, no_cache: false };

test("a job's settings read as its command line, the rest as chips", () => {
  const settings = publicSettings({
    "llm.enabled": true,
    "image.alt_enabled": true,
    "image.desc_enabled": true,
    "screenshot.enabled": true,
    "llm.keep_base": true,
    "cache.no_cache": true,
    "output.format": "json",
    "image.format": "webp",
    "image.quality": 85,
    "fetch.strategy": "static",
  });
  const view = requestView(["field notes.pdf"], rich, settings, false);
  assert.equal(view?.command, "markitai 'field notes.pdf' -o output/ --preset rich --keep-base -f json --no-cache");
  assert.deepEqual(view?.chips, [
    { key: "image.format", value: "webp" },
    { key: "image.quality", value: "85" },
  ]);
  // A switch the preset does not have spells the switches out instead of naming it.
  const ocr = requestView(["scan.png"], { ...rich, preset: "standard" }, { "llm.enabled": true, "ocr.enabled": true, "ocr.lang": "ja" }, false);
  assert.equal(ocr?.command, "markitai scan.png -o output/ --llm --ocr");
  assert.deepEqual(ocr?.chips, [{ key: "ocr.lang", value: "ja" }]);
  // The URL strategy is told for a URL only.
  assert.equal(requestView(["https://example.org/a"], null, { "fetch.strategy": "static" }, true)?.command, "markitai https://example.org/a -o output/ --strategy static");
  // Everything at its default: the bare command, which is what ran.
  assert.equal(requestView(["notes.txt"], emptyOptions(), {}, false)?.command, "markitai notes.txt -o output/");
});

test("without settings the request's own options are all that is shown", () => {
  const options = { ...emptyOptions(), preset: "minimal", llm: false, ocr: true, alt: false, desc: false, screenshot: false, no_cache: true, ocr_lang: "zh", ocr_all_pages: true };
  const view = requestView(["scan.pdf"], options, null, false);
  assert.equal(view?.command, "markitai scan.pdf -o output/ --ocr --no-cache");
  assert.deepEqual(view?.chips, [
    { key: "ocr.lang", value: "zh" },
    { key: "ocr.per_page_routing", value: "false" },
  ]);
  assert.equal(requestView(["scan.pdf"], null, null, false), null);
});

test("settings keep only dotted keys with plain values", () => {
  assert.deepEqual(publicSettings({ "image.format": "webp", "cache.no_cache": true, api_key: "x", "llm.model_list": [{}], "x.y": { a: 1 }, "bad key.z": 1 }), {
    "image.format": "webp",
    "cache.no_cache": true,
  });
  assert.equal(publicSettings(null), null);
  assert.equal(publicSettings([1]), null);
});

test("an answer requested again and used is no notice, in either wording", () => {
  const used = [
    "A model answer could not be used, so the request was sent again; a later answer was used",
    "The provider withheld a model answer as a recitation of published text, so the request was sent again; a later answer was used",
    "The model's JSON-text answer was not used (the answer dropped 3 of the 16 markers that keep the document's pages, pictures, links and code exactly as they are (“<u>” ⟦MKTI:0123456789abcdef:00000002⟧)); the request was sent again in JSON-text mode and a later answer was used",
    "The provider withheld the tool-call answer as a recitation of published text; the request was sent again in JSON-schema mode and a later answer was used",
  ];
  for (const text of used) assert.equal(isUsedRetry(text), true, text);
  // One that ended without an answer is still a warning.
  const failed = "LLM JSON-text answer was rejected (the answer dropped a marker); the request was sent again in JSON-text mode";
  assert.equal(isUsedRetry(failed), false);
  assert.deepEqual(rowWarnings([...used, failed]), [failed]);
  const groups = groupNotices([...used, failed].map((text) => ({ itemKey: "j/i1", itemName: "notes.pdf", text })));
  assert.deepEqual(groups.map((group) => group.kind), ["json_resent"]);
});

test("the command wraps between words, each flag kept with its value", () => {
  const view = requestView(["field notes.pdf"], null, { "output.profile": "obsidian", "cache.no_cache": true }, false);
  assert.deepEqual(view?.words, ["markitai", "'field notes.pdf'", "-o", "output/", "--profile", "obsidian", "--no-cache"]);
  assert.deepEqual(wrapUnits(view?.words ?? []), ["markitai", "'field notes.pdf'", "-o output/", "--profile obsidian", "--no-cache"]);
});

test("a request naming a preset this page does not know spells its switches out instead of crashing", () => {
  // An API job submitted with a configured preset the server's table does not list.
  const team = { ...emptyOptions(), preset: "team", llm: true, ocr: true, alt: false, desc: false, screenshot: false };
  assert.equal(requestView(["notes.pdf"], team, null, false)?.command, "markitai notes.pdf -o output/ --llm --ocr");
  assert.equal(
    requestView(["notes.pdf"], team, { "llm.enabled": true, "ocr.enabled": true, "image.format": "webp" }, false)?.command,
    "markitai notes.pdf -o output/ --llm --ocr",
  );
  // A CLI history entry (`markitai notes.pdf --preset team`): its options carry the preset, its settings what ran.
  const cli = { ...emptyOptions(), preset: "team" };
  const view = requestView(["notes.pdf"], cli, { "ocr.enabled": true, "ocr.lang": "ja" }, false);
  assert.equal(view?.command, "markitai notes.pdf -o output/ --ocr");
  assert.deepEqual(view?.chips, [{ key: "ocr.lang", value: "ja" }]);
  // A Python 1.2.1 job: a preset name and its switches, no settings.
  const python = { ...emptyOptions(), preset: "Team Notes", llm: false, ocr: false, alt: false, desc: false, screenshot: false };
  assert.equal(requestView(["notes.pdf"], python, null, false)?.command, "markitai notes.pdf -o output/");
  // A preset the server lists is named while the request equals it.
  const table = { team: { llm: true, ocr: true, alt: false, desc: false, screenshot: false } };
  assert.equal(requestView(["notes.pdf"], team, null, false, table)?.command, "markitai notes.pdf -o output/ --preset team");
});

test("the copied command quotes every value and never reads a file name as an option", () => {
  // A configured preset with a space, or one a shell would expand, stays one quoted word.
  const table = { "team notes": { llm: true, ocr: false, alt: false, desc: false, screenshot: false }, "$(x)": { llm: false, ocr: true, alt: false, desc: false, screenshot: false } };
  const team = { ...emptyOptions(), preset: "team notes", llm: true, ocr: false, alt: false, desc: false, screenshot: false };
  assert.equal(requestView(["a.pdf"], team, null, false, table)?.command, "markitai a.pdf -o output/ --preset 'team notes'");
  assert.equal(requestView(["a.pdf"], team, { "llm.enabled": true }, false, table)?.command, "markitai a.pdf -o output/ --preset 'team notes'");
  const odd = { ...emptyOptions(), preset: "$(x)", llm: false, ocr: true, alt: false, desc: false, screenshot: false };
  assert.equal(requestView(["a.pdf"], odd, null, false, table)?.command, "markitai a.pdf -o output/ --preset '$(x)'");
  // The flag keeps its quoted value when the line wraps.
  assert.deepEqual(wrapUnits(requestView(["a.pdf"], team, null, false, table)?.words ?? []).slice(-1), ["--preset 'team notes'"]);
  // A file named like an option is written as a path; a quoted one stays quoted.
  assert.equal(requestView(["-o.txt"], emptyOptions(), {}, false)?.command, "markitai ./-o.txt -o output/");
  assert.equal(requestView(["-v notes.md"], emptyOptions(), {}, false)?.command, "markitai './-v notes.md' -o output/");
  assert.equal(requestView(["https://example.org/-a"], emptyOptions(), {}, true)?.command, "markitai https://example.org/-a -o output/");
});

test("an older request that names only its preset copies as that preset", () => {
  // pre-v1.22 web/API job: the preset and null switches, which follow it
  assert.equal(requestView(["notes.pdf"], { ...emptyOptions(), preset: "rich" }, null, false)?.command, "markitai notes.pdf -o output/ --preset rich");
  // one switch set against the preset: the rest still follow it when spelled out
  assert.equal(requestView(["notes.pdf"], { ...emptyOptions(), preset: "standard", screenshot: true }, null, false)?.command, "markitai notes.pdf -o output/ --llm --alt --desc --screenshot");
  // an unknown preset with null switches has nothing to spell out
  assert.equal(requestView(["notes.pdf"], { ...emptyOptions(), preset: "team" }, null, false)?.command, "markitai notes.pdf -o output/");
});

test("a submission with files and URLs keeps its URL strategy in the line", () => {
  // a file and a URL run with fetch.strategy static: the strategy is for the URL, and the line runs both
  assert.equal(requestView(["notes.pdf", "https://example.org/a"], null, { "fetch.strategy": "static" }, true)?.command, "markitai notes.pdf https://example.org/a -o output/ --strategy static");
  const inspector = readFileSync(new URL("../components/inspector.tsx", import.meta.url), "utf8");
  assert.match(inspector, /url: items\.some\(\(item\) => item\.kind === "url"\),/);
  assert.ok(!/items\.every\(\(item\) => item\.kind === "url"\)/.test(inspector));
});

test("a run kept off remote services copies with --no-remote-fetch", () => {
  // `markitai https://example.org/a -s jina --no-remote-fetch`, as history records it
  const view = requestView(["https://example.org/a"], null, { "fetch.strategy": "jina", "fetch.remote_consent": "never" }, true);
  assert.equal(view?.command, "markitai https://example.org/a -o output/ --strategy jina --no-remote-fetch");
  assert.deepEqual(view?.chips, []);
  // `ask` has no flag: a chip
  const ask = requestView(["https://example.org/a"], null, { "fetch.remote_consent": "ask" }, true);
  assert.equal(ask?.command, "markitai https://example.org/a -o output/");
  assert.deepEqual(ask?.chips, [{ key: "fetch.remote_consent", value: "ask" }]);
});

test("a submission whose items were all run again alike tells how they ran", () => {
  const asked = { ...emptyOptions(), ocr: true, ocr_lang: "xx" };
  const first = { options: asked, settings: { "ocr.enabled": true, "ocr.lang": "xx" } };
  // Retry after a language the service could not read leaves `ocr_lang` to the service.
  const again = { options: { ...emptyOptions(), ocr: true }, settings: { "ocr.enabled": true } };
  assert.deepEqual(sharedRun([again]), again);
  assert.equal(requestView(["scan.png"], sharedRun([again])?.options, sharedRun([again])?.settings, false)?.chips.length, 0);
  assert.deepEqual(requestView(["scan.png"], first.options, first.settings, false)?.chips, [{ key: "ocr.lang", value: "xx" }]);
  // Key order is the backend's own; the same values are the same run.
  const reordered = { options: Object.fromEntries(Object.entries(again.options).reverse()) as typeof again.options, settings: { ...again.settings } };
  assert.deepEqual(sharedRun([again, reordered]), again);
  // Items that ran differently leave the submission's own request.
  assert.equal(sharedRun([first, again]), null);
  assert.equal(sharedRun([again, { options: again.options, settings: { "ocr.enabled": true, "ocr.lang": "ja" } }]), null);
  // Nothing of their own: an older or another backend, or no item yet.
  assert.equal(sharedRun([{ settings: again.settings }]), null);
  assert.equal(sharedRun([again, {}]), null);
  assert.equal(sharedRun([]), null);
  // A backend without recorded settings still gives the options.
  assert.deepEqual(sharedRun([{ options: again.options }]), { options: again.options, settings: null });
});

test("a submission whose items ran with other options than one another says so", () => {
  const asked = { ...emptyOptions(), ocr: true, ocr_lang: "xx" };
  const first = { options: asked, settings: { "ocr.enabled": true, "ocr.lang": "xx" } };
  const again = { options: { ...emptyOptions(), ocr: true }, settings: { "ocr.enabled": true } };
  // One of two was retried: the summary keeps what was asked, and tells that it is not how all ran.
  assert.equal(sharedRun([first, again]), null);
  assert.equal(ranApart([first, again]), true);
  assert.equal(ranApart([again, { options: again.options, settings: { "ocr.enabled": true, "ocr.lang": "ja" } }]), true);
  // All as asked, or all run again alike: one request is how they ran.
  assert.equal(ranApart([first, { ...first }]), false);
  assert.equal(ranApart([again, { options: Object.fromEntries(Object.entries(again.options).reverse()) as typeof again.options, settings: { ...again.settings } }]), false);
  // An item a backend tells nothing of is not one that ran otherwise.
  assert.equal(ranApart([again, {}]), false);
  assert.equal(ranApart([first, again, { settings: again.settings }]), true);
  assert.equal(ranApart([{}, {}]), false);
  assert.equal(ranApart([]), false);
});

test("batchRequestView builds safe, exact, directly runnable shell commands for all batch shapes", () => {
  const minimal = { ...emptyOptions(), preset: "minimal" as const };
  const urls = [
    { name: "https://example.org/a", kind: "url" as const },
    { name: "https://example.org/b?x=1&y=2", kind: "url" as const },
  ];
  assert.equal(
    batchRequestView(urls, null, minimal, null)?.command,
    "for target in \\\n  https://example.org/a \\\n  'https://example.org/b?x=1&y=2'\ndo\n  markitai \"$target\" -o output/ --preset minimal\ndone",
  );
  // Display label (e.g. `.urls` or folder name) never drops or adds unrelated inputs.
  const mixedWithUrlLabel = [
    { name: "https://example.org/a", kind: "url" as const },
    { name: "notes.pdf", kind: "file" as const },
  ];
  const mixedCmd = batchRequestView(mixedWithUrlLabel, "news.urls", minimal, null)?.command ?? "";
  assert.match(mixedCmd, /https:\/\/example\.org\/a/);
  assert.match(mixedCmd, /notes\.pdf/);
  assert.ok(!mixedCmd.includes("news.urls"), "must not collapse mixed batch to display label");

  // Folder batch keeps exact submitted members, notes local path provenance, and quotes spaces / leading dashes safely.
  const folderFiles = [
    { name: "papers/a.pdf", kind: "file" as const },
    { name: "-odd name.pdf", kind: "file" as const },
  ];
  assert.equal(
    batchRequestView(folderFiles, "papers", minimal, null)?.command,
    "# Uploaded file names may need local path edits if they came from subfolders.\nfor target in \\\n  papers/a.pdf \\\n  './-odd name.pdf'\ndo\n  markitai \"$target\" -o output/ --preset minimal\ndone",
  );

  // Embedded newlines / control characters are rejected at the copy boundary (P0 guard).
  assert.equal(
    batchRequestView(
      [
        { name: "https://example.org/ok\nEOF\ntouch /tmp/pwned", kind: "url" as const },
        { name: "https://example.org/b", kind: "url" as const },
      ],
      null,
      minimal,
      null,
    ),
    null,
  );
  assert.equal(requestView(["https://example.org/ok\nid"], minimal, null, true), null);
});
