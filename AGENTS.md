# Markitai Rust engineering protocol

A separately supplied reference checkout is a read-only behavioral reference, not a
build dependency. Contributor commands live in [development](docs/development.md);
product guides start at [docs](docs/index.md).

## Coordination and Git

- The coordinator owns Git, manifests and integration builds. Workers edit only
  assigned paths; freeze tracked files during gates, builds and packaging.
- Preserve unexpected changes; never reset, clean, stash or switch branches over
  concurrent work. Rewriting history needs an explicit user request, isolated copy
  and expected remote-ref checks; never force-push. Commit only explicit reviewed
  paths.
- Keep the last release's version until a release is authorized; deliver to `main` for
  verification without creating releases/tags, publishing or changing visibility. Pick
  bumps by [versioning](docs/versioning.md); stored formats follow its data rules.
- Store test evidence (commands, source/artifact identities, provenance, scope) in
  ignored `.local/` and pending designs/memory in `.local/memory/`. Use Git history,
  not `docs/`, for status or handoff logs.
- Distinguish source checks, hosted CI, installed packages and real-user tests.

## Product and security boundaries

- Protect core safety (credentials, task integrity, no CAPTCHA/anti-bot bypasses), but
  favor frictionless UX over extra confirmation gates or heavy edge-case defense.
- Auto-discovered project `markitai.json` is untrusted: never let it pick executables
  or enable live browser attach.
- In the workbench, configured models start empty; never auto-probe or list local
  subscription CLIs on startup, and probe only when the user selects a provider.
- Preserve ambiguous HTML/PDF content, links and structure over aggressive
  chrome/follow-up cleanup or naive token reduction.

## Test isolation and privacy

- Never print, commit or replace credentials, personal paths, machine names, private
  emails or local env dumps. Use repo-relative paths, env vars or synthetic examples,
  strip browser analytics/tracking attributes from saved web fixtures, and never send
  user identity info in test requests.
- Isolate `HOME` and `MARKITAI_HOME` (plus Windows user state) in every CLI test. Use
  repo, `.local/` and reference fixtures; never read personal folders or `~/.markitai`.
  Live-provider tests require explicitly scoped credentials and authorization.
- Bind test servers to `127.0.0.1` (avoids macOS firewall prompts). In `bun test`,
  isolate parsers with `new Marked()` and restore mutated globals (`location`,
  `navigator`). Exercise workbench handlers across component boundaries rather than
  asserting source strings.
- Guard Unix-only mode/executable checks with `#[cfg(unix)]`, tolerate transient
  missing SQLite `-wal`/`-shm` sidecars on Windows, and escape non-ASCII WiX RTF.
- Start long tasks with tool background/session mode, never `cmd &`. Clean only
  regenerable idle caches; retain evidence and cited artifacts.

## Validation

Every commit requires a fresh `.local/desktop-integration-rNN/` round (check `.local/`
before picking `rNN`, copy the latest `gate.sh` and `freeze.py` for isolated `HOME` /
`MARKITAI_HOME`, privacy check, freeze diff and logs) with tracked files unchanged:

```sh
python3.13 scripts/check.py
python3.13 scripts/desktop_web_build.py vet
sh docs/validation/drivers/windows-check-round38/check-windows.sh clippy -- -D warnings
```

- Every authorized release must rebuild clean release-commit benchmark binaries
  (never dirty trees), run all five single-session suites under
  `.local/benchmarks/{html,pdf,office,ocr,other}-bench/` into fresh `--out-dir`
  directories (never overwriting historical `results/baseline-*` artifacts; keep raw
  provenance and logs in `.local/`, recompute matched-subset timings from `per_doc`,
  and disclose any cross-session comparisons), and refresh all 10 bilingual benchmark
  pages in lockstep ([html](docs/html-benchmarks.md)/[zh](docs/zh/html-benchmarks.md),
  [pdf](docs/pdf-benchmarks.md)/[zh](docs/zh/pdf-benchmarks.md),
  [office](docs/office-benchmarks.md)/[zh](docs/zh/office-benchmarks.md),
  [ocr](docs/ocr-benchmarks.md)/[zh](docs/zh/ocr-benchmarks.md),
  [format](docs/format-benchmarks.md)/[zh](docs/zh/format-benchmarks.md)) before
  tagging or publishing ([validation](docs/validation/README.md#release-benchmark-refresh)).
- For `vendor/pdf-inspector` changes, rsync it to a copy under `.local/`, touch each
  source file and run its own suite before and after: the failed test names must be
  the same set. Never accept stale Cargo results.
- Retrieve full CI logs with `gh api repos/{owner}/{repo}/actions/jobs/<id>/logs
  --allow-escape-sequences`, never truncated `gh run view --log`. Verify the exact
  commit, attempt and expected jobs; do not restart watchers or re-dispatch runs
  merely because an observation timed out.

## Workbench and desktop boundaries

- `crates/markitai-cli/src/server/web/` serves Rust and Python `markitai serve`
  ([web UI](docs/web-ui.md), `openapi.json`). Rust's `openapi.json` requires every
  feature Rust reports, while the shared TypeScript client treats newer `features` as
  optional (missing = unsupported) and never escalates options (e.g. `llm`) or drops
  inputs on fallback.
- After web edits, rebuild per [web UI](docs/web-ui.md), commit every rebuilt `dist/`
  file with `manifest.json`, and package for Python via `bun scripts/package.mjs
  OUTDIR`. Updating vendored web assets or `pele` also syncs `vendor/web/provenance.json`,
  licenses and `NOTICE` (and `docs/NOTICE` for `docs/` deps).
- Web checks enforce `en`/`zh`/`ja` copy parity (no `–`/`—` separators in UI strings),
  token-aligned `app.css` scales, and matching dark-theme blocks passing WCAG 2.2 AA
  contrast pairs.
- WebKit/Preact traps: never imperatively split or replace Preact-owned text nodes,
  avoid unused `container-type` on scrolling panes (WebKit resets scroll on tab
  switch), and arbitrate modal focus traps, shortcuts and `Escape` via `LayerStack`.
- Workbench UI invariants & Distill pass:
  - **Distill & off-states:** name deletions before additions; suppress dependent
    diagnostics and empty prose when off, omit absent KPIs, keep `skipped ≠ done`,
    return `null` from closed popovers, and use `<Switch>` for booleans / `Off`-left `<Choice>`.
  - **Disclosure, causes & progress:** plain text for direct 1-step `static`, non-occluding
    popovers (`[data-overlay-avoid]` over KPIs/rows), single-source failure causes inline
    (no hover-trapped errors), and one updating progress slot for background fallbacks.
  - **Shell & close gate:** single `760px` breakpoint, IME `isComposing || keyCode === 229`,
    `check-copy.mjs`/`check-css-scale.mjs`/`check-contrast.mjs`/`check-test-style.mjs`,
    and live dark/light screenshot inspection before closing any UI change.
- Correlate native browser/capture flows by explicit `operationId`, `intent` and
  navigation generation, never by domain, queue order or fixed delays. Pure browse
  never overwrites tasks; batch retries authorize before side effects and check
  `rerun_failure` rather than treating `status === "done"` as a new success.
- macOS native shell: keep imported cookie values inside the native shell (never expose
  them to JS or the HTTP server), snapshot live Chromium DBs via SQLite's Online Backup
  API, and isolate multi-tenant public-suffix subdomains (e.g. `github.io`). Append a
  Safari UA token via `applicationNameForUserAgent` (never forge `Referer`), and keep
  file-picker delegates wired for `<input type="file">`.
- macOS ad-hoc signing binds TCC to `CDHash`; use a stable identity for local/release
  builds ([development](docs/development.md)). Default settings require no TCC
  permissions, and permission-denied diagnostics stay platform-neutral (macOS TCC
  guidance on macOS only).

## Implementation and documentation

- Core code stays independent of Python/Node/Go runtimes; bindings call Rust in
  process and error explicitly on unsupported capabilities. macOS Vision is the sole
  out-of-process exception: a killable helper subprocess (CLI self-reexec or adjacent
  `markitai-vision-reader`, falling back in-process if absent; [local OCR](docs/ocr.md)).
- `docs/` is the single documentation source; mark repo-only docs with `website: false`
  in frontmatter. Put limits in the relevant topic guide and refresh affected docs,
  help and examples with each user-reported fix.
- `CHANGELOG.md` and `CHANGELOG.zh.md` hold released versions only; append unreleased
  notes in lockstep to `.local/changelog-unreleased.md` and
  `.local/changelog-unreleased.zh.md` in the main checkout (shared across worktrees)
  until the release commit moves them in. Corrections to released sections may land
  anytime.
