# Web Workspace

`markitai serve` opens a web workbench on your machine: drop in files or a folder, paste links, watch progress, compare each result with its original and download everything. It speaks English, Chinese and Japanese and works on a phone.

Jobs and history stay on disk. Nothing leaves the machine except what goes to the fetch strategies, the default public X tombstone fallback unless disabled ([Fetch Policy](./fetch-policy.md#remote-readers-and-local-only-urls)), and the LLM providers you configure.

![The markitai web workbench: a converted one-page PDF open in a window centred over the dimmed list of conversions, on its Compare tab. The original page on the left and its Markdown on the right both outline the same diagram: Files and URLs, markitai, Markdown.](./images/workbench.png){.light-only}
![The markitai web workbench: a converted one-page PDF open in a window centred over the dimmed list of conversions, on its Compare tab. The original page on the left and its Markdown on the right both outline the same diagram: Files and URLs, markitai, Markdown.](./images/workbench.dark.png){.dark-only}

## Starting the Server

The workbench is built into `markitai`: nothing else to install.

::: code-group
```bash [Linux/macOS]
curl -fsSL https://markitai.dev/setup.sh | sh
```

```powershell [Windows]
powershell -ExecutionPolicy ByPass -c "irm https://markitai.dev/setup.ps1 | iex"
```
:::

```bash
markitai serve
```

The browser opens `http://127.0.0.1:3600` with the access token.

| Flag | Default | Description |
|------|---------|-------------|
| `--host` | `127.0.0.1` | Interface to bind. `0.0.0.0` lets other devices in |
| `--port` | `3600` | Port to listen on (`0`: any free port) |
| `--no-open` | off | Do not open the browser |
| `--no-auth` | off | Disable the access token |
| `--allowed-host <hostname>` | — | Extra hostname to accept when you browse to a DNS name instead of an IP (repeatable) |
| `-c, --config <path>` | — | Another config file, as for conversions |
| `--config-json <json>` | — | Overrides merged over the config file |

One server runs per `~/.markitai`; it prints its address and the folder where jobs are kept.

## Access Token

At startup the server prints a URL ending in `#token=…`; the browser it opens uses it. Every client needs the token, this machine included: open that URL, and have scripts send `Authorization: Bearer <token>`.

```mermaid
flowchart LR
  R[Request] --> T{Token?}
  T -->|server token| A[Admin: everything]
  T -->|user token| U[Own conversions only]
  T -->|none| N[Refused, 401]
```

- **Persisted by default:** The generated 8-character access code (`XXXX-XXXX`) is saved with owner-only permissions in `~/.markitai/serve/admin-token` and reused across restarts, so signed-in local and LAN browsers keep working without re-copying the URL. Repeated wrong credentials against a generated short code are rate-limited (`429` with `Retry-After`). Set **`MARKITAI_SERVE_TOKEN`** in the environment (not `.env`) to override it with a custom value.
- **`--no-auth`** drops the token: this machine gets everything and hides **Settings → Access token** (a direct visit notes that authentication is disabled); other devices may upload, download and use history, but submit no URL and reach no settings.
- **Settings → Access token** regenerates (and persists) a new admin token, signs out, and creates **user tokens** for other people: they convert files and public URLs, see only their own conversions and can bring their own models.

Downloads use single-use links that expire after a minute, so the token never lands in the browser history. Details: [access tokens](./serve-reference.md#access-tokens) and [user tokens](./serve-reference.md#user-tokens).

## Accessing from Other Devices

Bind every interface, then open the printed token URL on the phone or laptop:

```bash
markitai serve --host 0.0.0.0
```

Reaching it through a DNS name rather than an IP? Add `--allowed-host convert.example.com`. Unknown hostnames are refused, which blocks DNS-rebinding attacks from web pages.

::: warning
The token URL is a credential. Whoever holds it can run conversions with your LLM providers and read, download or delete history. Share it only with devices you trust.
:::

## The Workspace

| Place | What it does |
|-------|--------------|
| **Convert** | Paste URLs (one per line), drop files or a folder, or **Upload**. Nothing is sent before **Convert**. A `.urls` file is a list of URLs, as on the command line |
| **Options** | A dialog (a sheet from the bottom on a phone): Preset, **LLM & OCR**, **Images & screenshots**, **Output format** (profile, [document JSON](./cli.md#format)), **Fetch strategy**, **Document engine**, **Page handling**, **Raw output & cache**, and a collapsible **CLI command** disclosure to copy. A dot on **Options** means the choices differ from the defaults; **Save as default** stores them |
| **Conversions** | Every item, grouped by submission, live. Filter by name, Failed, Skipped (`skipped` stays distinct from `done`), or Notices; open **All conversions** / batch inspection for cause-grouped failure summaries; check rows to **Re-convert…** or delete several; **Stop remaining** stops what has not started; "⋯" has **Download all .zip** and **Retry failed** |
| **Conversion window** | Click an item: **Preview** (Rendered with tables, math and diagrams, Source, Diff, and one-click **Copy Markdown**), **Compare** (the original beside the Markdown, with matching parts outlined and **Copy**), **Files** (every output file and the kept original; `.zip` appears only when more than one downloadable file exists), **Details** (outcome KPIs omitting Cost unless LLM was requested or ran, source size, models, URL **Fetch strategy**—plain text for direct 1-step `static`, a single-line non-wrapping inline fallback trail directly in the row on multi-step recoveries, and a concise status with an inline attempt ledger inside diagnostics on failure—compact height for 1-tab failed items, request options as a command line, and notices) |
| **Settings** | Appearance, Models, Access token (hidden under `--no-auth` or desktop app), Config (purpose-grouped **Web fetching**, **Built-in browser** on macOS Desktop, and **Web clipper** cards, plus safe **Reset to defaults**) |

In the window, ↑/↓ moves between items, **⌘F** / **Ctrl+F** searches the document (Preview and Compare), **C** opens Compare, **F** fills the browser and Escape closes it. On a phone the places move to a bottom bar and the window fills the screen.

- **Cost** is shown only when it is known: an unpriced model reads "unknown", never `$0`, and a partly priced item "at least" its amount.
- **Notices** flag what did not fail but deserves a look: pages that look scanned, hidden PDF text, OCR that found nothing, slides that could not be rendered, an LLM step that failed and kept the plain result.
- **Limits**: 1000 items per job, 100 MB per file, 5 GB per upload.

More on each place: [workspace details](./serve-reference.md#workspace-details).

### Presets, Overrides and Commands

Presets match the CLI:

| Preset | LLM | alt | desc | screenshot | OCR |
|--------|:---:|:---:|:----:|:----------:|:---:|
| `minimal` | – | – | – | – | – |
| `standard` | ✓ | ✓ | ✓ | – | – |
| `rich` | ✓ | ✓ | ✓ | ✓ | – |

No preset turns on OCR: you pick it yourself. Picking a preset resets those five switches; changing one keeps the rest and shows **Custom**.

## LLM Settings

**Settings → Models** edits the same configuration as `markitai config`, for web jobs and later CLI runs alike. When no models are configured, the page starts clean and empty (local `codex`, `claude`, and `copilot` sessions are not auto-detected or listed in the background). **Add models** opens a picker of about 95 providers and probes a provider on demand only after you select it: enter a key (and an address for a server of your own), then pick models from the provider's list or type their IDs. A key variable set on the server (`OPENAI_API_KEY`, ...) shows up as a ready connection; the (i) beside a key field names the variable. Kimi's open platform and Kimi Code are one **Kimi** card: paste either key and its models are saved under the service that accepts it. Stored keys are only ever shown masked (`sk…7890`).

**Test** says why a model failed: no key, key rejected, unknown model, rate-limited, unreachable, timed out, or another provider error, with the provider's own message.

The settings page never sends a key to an address you did not save it with, and never sends the server's own logins anywhere: see [key and address rules](./serve-reference.md#llm-settings-rules). Subscriptions run through their CLIs on the server's machine; the picker names the command that installs or signs in a missing one ([Subscriptions](./subscriptions.md)).

**Settings → Config** edits the configuration file as text, secrets masked, with a line diff before saving: see [Config](./serve-reference.md#edit-config).

## History

```mermaid
stateDiagram-v2
  direction LR
  [*] --> Queued
  Queued --> Running
  Queued --> Stopped: Stop remaining
  Running --> Done
  Running --> Failed
  Failed --> Queued: Retry
  Stopped --> Queued: Retry
  Done --> [*]: 7 days later
```

- Finished jobs stay in **Conversions** for `history.retention_days` (default 7 days; configurable from **Settings → Config** as `1`–`3650` days or `null` to keep until deleted, applying immediately without restarting), through reloads and restarts, under `~/.markitai/serve/jobs/`. Expired files are deleted at startup and hourly while the server runs.
- CLI runs started with [`--record-history`](./cli.md#record-history) appear too; Details says "Recorded by: the command line". Their URL items can be retried or enhanced; their file items cannot, because the CLI keeps only the outputs.
- An `--llm-batch` run that stopped waiting lists its pending items as skipped (pending batch). Collect them with the `markitai --llm-batch-collect` command the run printed; the workbench refuses to retry them, which would pay twice.

## Updating

The startup lines name a newer release; click the **Markitai v…** button in the sidebar footer (on a phone, the version line in Settings) and press ↻ to check now. `markitai update` updates the program and offers to restart the server: it lets running and queued conversions finish, then comes back on the same address with the same token. If the new version does not start, the old one is put back.

## API

The workbench runs on a REST + SSE API that scripts call with the same token: `POST /api/jobs` to submit, `GET /api/jobs/{job_id}/events` for progress, `GET /api/jobs/{job_id}/archive` for the zip. The OpenAPI document is `GET /api/openapi.json`. Routes and the main error codes: [API reference](./serve-reference.md#api).

```bash
curl -H "Authorization: Bearer $MARKITAI_SERVE_TOKEN" \
  -F files=@note.txt -F 'options={}' http://127.0.0.1:3600/api/jobs
```
