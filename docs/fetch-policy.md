# Fetch Policy Engine

For a URL, markitai tries fetch strategies one at a time, local first, until one returns usable content. General URLs leave your machine for a remote reader (`defuddle`, `jina`, `cloudflare`) only when you choose one or opt in; the one default external fallback is the public X mirror (`api.vxtwitter.com`) when a public, non-credentialed X/Twitter status URL hits an unauthenticated login/age tombstone (disable with `fetch.remote_consent: never`, `--no-remote-fetch`, `MARKITAI_NO_REMOTE_FETCH=1`, `local_only_patterns`/`NO_PROXY`, or `fetch.playwright.cookies`).

## Browser

Pages that need JavaScript and web screenshots use a local Chrome, Chromium or Edge, which markitai drives directly over CDP in Rust (no Node or Python Playwright runtime). The setup script offers to install one when none is found (the optional parts, default yes):

::: code-group
```bash [Linux/macOS]
curl -fsSL https://markitai.dev/setup.sh | sh
```

```powershell [Windows]
powershell -ExecutionPolicy ByPass -c "irm https://markitai.dev/setup.ps1 | iex"
```
:::

<details>
<summary>Without the setup script</summary>

`markitai doctor --fix` downloads Google's Chrome for Testing headless shell into `~/.markitai/browsers/native` (not on Windows ARM64), with file locking, redirect rejection, strict size bounds (`1 MiB` manifest, `512 MiB` archive, `1.5 GiB` / `16,384` entries expanded), CDP launch self-test, and atomic receipt publication. An explicit broken `MARKITAI_BROWSER_EXECUTABLE` or `fetch.playwright.executable_path` is not silently replaced. `markitai doctor` caches its browser launch probe for 7 days in `doctor-chromium-launch.json` (macOS `.app` bundles check `--version` only; Windows tolerates slow first-launch AV scans). markitai looks for a browser in this order: `MARKITAI_BROWSER_EXECUTABLE`, `fetch.playwright.executable_path`, its own install, `PATH`, Windows standard locations (Edge included), then Playwright's browser folder (`PLAYWRIGHT_BROWSERS_PATH`, else its default cache). On macOS, implicit auto-discovery skips `.app` bundles (such as `/Applications/Google Chrome.app`) so conversions never trigger macOS App Management warnings; install Chrome Headless Shell via `markitai doctor --fix` (or Settings → Config), or explicitly opt into a local `.app` browser via `fetch.playwright.executable_path` / `MARKITAI_BROWSER_EXECUTABLE` and grant Markitai (or your terminal) **App Management** permission in macOS System Settings → Privacy & Security → App Management.

Browser fetching runs with Chromium's sandbox enabled (Linux refuses running as root; use a non-root user in containers) and never solves CAPTCHAs or impersonates human interaction.

</details>

## Strategy Selection Logic

- **`-s <strategy>`** (`static`, `playwright`, `defuddle`, `jina`, `cloudflare`): that one strategy. A chosen remote reader that is refused or fails does not end the conversion: the page is read locally (static, then the browser), and no other remote service is asked.
- **Custom order**: a domain profile's `strategy_priority` or `prefer_strategy`, or the global `fetch.policy.strategy_priority`.
- **`auto`** (default): one of the orders below, up to `max_strategy_hops` strategies; the first result that passes [validation](#result-validation) wins:

```mermaid
flowchart TD
  U["URL with -s auto"] --> L{"Local-only URL?"}
  L -->|yes| LO[Local strategies only]
  L -->|no| S{"Browser domain?"}
  S -->|"learned"| B[Browser, then remote]
  S -->|"in your fallback_patterns"| BS[Browser, static, then remote]
  S -->|no| D[Static, browser, then remote]
```

A local-only URL is private, carries credentials, or matches `local_only_patterns` or `NO_PROXY` ([below](#remote-readers-and-local-only-urls)); this also wins over a custom order.

For each URL conversion, markitai tracks the ordered list of attempted strategies (`fetch_chain`), per-step outcomes with optional machine-readable codes and concise failure reasons (`fetch_attempts`: `{ strategy, outcome, code?, reason? }`, e.g. `code: "browser_unavailable"` when no local browser is available, `code: "partial_text"` when a kept JS shell is returned, or structured `builtin_browser` failure codes reported via `POST /api/jobs/{job_id}/items/{item_id}/attempts`), and the final winning strategy (`fetch_strategy`: `static`, `playwright`, `attach`, `vxtwitter`, `defuddle`, `jina`, `cloudflare`, or `builtin_browser` on desktop browser-captured retries). These optional fields are recorded on `markitai serve` URL items and CLI `--record-history` archives (omitted for local files). In the workbench **Details** view, direct 1-step `static` fetches show plain text, multi-step recoveries render the fallback trail inline on a single non-wrapping line directly in the **Fetch strategy** row (prior failed step(s) and concise reason(s) `→` winning strategy, without popovers), and failed URLs show a concise status in the row with the full attempted strategy chain inline inside diagnostics.

### Default Order

The built-in static fetcher reads most articles without a browser and sends the URL nowhere (`static` → local browser → opt-in `defuddle` → `jina` → `cloudflare`):

<StrategyChain />

### Browser-first Orders

Domains in a `fetch.fallback_patterns` list you write yourself (and their subdomains) start with the browser in CLI `auto` (`playwright` → `static` → opt-in remote readers; `serve`, `mcp`, and language bindings ignore `fetch.fallback_patterns`):

<StrategyChain mode="listed" />

Domains markitai [learned](#spa-learning) need JavaScript skip the static try (`playwright` → opt-in remote readers):

<StrategyChain mode="learned" />

The built-in `fallback_patterns` list that `markitai config list` shows has no effect; X posts read faster from the static page.

<details>
<summary>X/Twitter posts</summary>

`auto` reads a post from X's own static page with a native post reader (`<user>-status-<id>.md`), usually in one or two seconds. Mirror addresses (`fxtwitter.com`, `vxtwitter.com`, `fixupx.com`, ...) are read as the `x.com` post, and `t.co` links are resolved with one request each.

When X gates a public, non-credentialed status URL behind an unauthenticated login/age tombstone (`BlurredMediaTombstone`), or when a rendered public X video post exposes only a placeholder without recoverable MP4 streams, `auto` may fall back to or enrich playable video links from the public X mirror (`api.vxtwitter.com` / `api.fxtwitter.com`) with a non-fatal notice unless external fallbacks are disabled (`fetch.remote_consent: never`, `--no-remote-fetch`, `MARKITAI_NO_REMOTE_FETCH=1`, `local_only_patterns`/`NO_PROXY`, configured `fetch.playwright.cookies`, or user-token `serve` jobs). Explicit remote strategies (`-s defuddle|jina|cloudflare`) never silently send the URL to `api.vxtwitter.com`. When disabled or unavailable, a tombstoned post returns a login refusal pointing to `x.com` cookies (`fetch.playwright.cookies` with `-s playwright`) or `-s defuddle` / `fetch.remote_consent`.

</details>

### Remote Readers and Local-only URLs

The remote readers are defuddle.md, Jina Reader and Cloudflare Browser Rendering (your account). markitai tries them one at a time, so a URL reaches only the one being tried:

| Service | Endpoint & Auth | Notes |
|---------|-----------------|-------|
| **defuddle** | `GET https://defuddle.md/<percent-encoded-URL>` (no key) | Markdown + frontmatter; cached up to 5 min upstream |
| **jina** | `GET https://r.jina.ai/<URL>` (`Accept: application/json`, optional `fetch.jina.api_key` / `JINA_API_KEY`) | `--no-cache` sends `X-No-Cache: true` |
| **cloudflare** | `POST https://api.cloudflare.com/client/v4/accounts/<id>/browser-rendering/content` (`api_token` + `account_id`) | For files (`-b cloudflare`), Workers AI `toMarkdown` converts supported formats; unsupported formats and `--ocr`/`--screenshot` runs stay native; external charges are excluded from LLM cost subtotals |

| `fetch.remote_consent` | `auto` falls back to them | `-s defuddle/jina/cloudflare` | `fetch.strategy` set to remote |
|------------------------|---------------------------|-------------------------------|--------------------------------|
| not written (`config list` shows `always`) | never for general URLs (public X tombstones may use `api.vxtwitter.com` unless opted out); a failure they might fix says how to allow them | runs | runs |
| `always`, written by you | yes; one line on stderr the first time | runs | runs |
| `ask` | asks once per run on a terminal; without one (or with `--quiet`) skipped, with a note | runs | prompts on a terminal; refused without one |
| `never`, or `--no-remote-fetch` | never | refused, then read locally | refused |

```bash
markitai config set fetch.remote_consent always   # the remote fallback 1.x had by default
```

Always local, whatever the strategy or setting:

- localhost, private IPs and intranet names (`.local`, `.internal`, `.lan`, `.home`, `.corp`, single-label hosts), and hosts that resolve to them
- URLs with credentials: userinfo; a query or fragment parameter named like a secret (`token`, `key`, `password`, `pass`, `pw`, `passphrase`, `sig`, `code`, `session`, `apiKey` and similar); a JWT or long random-looking path segment; a token after `/reset/`, `/verify/`, `/token/`, `/invite/` and similar routes (a short code with a digit, `/verify/123456`, counts)
- everything under `MARKITAI_NO_REMOTE_FETCH=1`

Messages, `--json`, front matter, reports, history and the web workspace show such a URL without its userinfo and with each secret path segment and secret query value as `REDACTED`; the log shows `[REDACTED]` and keeps no query or fragment. `fetch.policy.local_only_patterns` and `NO_PROXY` keep matching domains local too; `-s` for one run overrides them for a public URL. In `markitai serve` only a written `always` enables general remote fallback, and a [user token](./serve-reference.md#user-tokens)'s jobs never use a remote reader; MCP and the bindings never fall back to general remote readers (`defuddle`, `jina`, `cloudflare`), while public, non-credentialed X status login tombstones in admin `serve`, MCP, and the bindings follow the same `api.vxtwitter.com` fallback and opt-out rules above.

## Sites that refuse automated clients

| Sites | Default `auto` | Workaround |
|-------|----------------|------------|
| Juejin, CSDN, Jianshu, cnblogs, SegmentFault, sspai, 36Kr, Huxiu, InfoQ, V2EX, dev.to, GitHub, HN, Weibo articles | Static works | Dedicated [site readers](./html.md#reading-sites) clean markup |
| WeChat (`mp.weixin.qq.com`), OSCHINA, Yuque, public Notion | Local browser works | Handled automatically by `auto` when Chrome is installed |
| Zhihu, Douban, Bilibili opus/columns, Toutiao, Reddit, Quora, Stack Overflow, Hashnode, Medium | Refused (anti-bot / captcha / login) | Enable **Signed-in local browser** (`--attach fallback` or `fetch.playwright.attach: "fallback"` with `chrome://inspect/#remote-debugging` in Chrome 144+/Edge), use **Extract in browser** (or import site cookies from a local Chrome/Edge/Brave/Arc profile) in macOS Desktop so future conversions reuse the persistent session automatically, clip any page with the **Bookmarklet** in Settings → Config (Safari/Firefox/any browser), save HTML from your browser (not MHTML) and convert locally, or configure your own signed-in cookies in `fetch.playwright.cookies` with `-s playwright` (cookies are never sent to static HTTP or remote services) |

## Configuration

In `markitai.json`:

```json
{
  "fetch": {
    "remote_consent": "always",
    "policy": { "max_strategy_hops": 5, "local_only_patterns": ["*.corp.example"] },
    "domain_profiles": {
      "app.example.com": { "wait_for": "networkidle", "extra_wait_ms": 2000 },
      "docs.example.com": { "prefer_strategy": "static" }
    }
  }
}
```

### Policy Options

| `fetch.policy` | Default | Description |
|--------|---------|-------------|
| `enabled` | `true` | Strategy ordering on or off |
| `max_strategy_hops` | `5` | Strategies to try (1–6) |
| `strategy_priority` | `null` | Global strategy order |
| `local_only_patterns` | `[]` | Local-only domains and IPs (`NO_PROXY` syntax) |
| `inherit_no_proxy` | `true` | Treat `NO_PROXY` entries as local-only too |

### Domain Profiles

A profile applies to its exact `host[:port]`, not to subdomains.

| `fetch.domain_profiles.<domain>` | Default | Description |
|--------|---------|-------------|
| `wait_for_selector` | `null` | CSS selector to wait for |
| `wait_for` | `null` | `load`, `domcontentloaded` or `networkidle`; unset inherits `fetch.playwright.wait_for` |
| `extra_wait_ms` | `null` | Longest extra wait, ends once the page settles; unset inherits `fetch.playwright.extra_wait_ms` |
| `prefer_strategy` | `null` | Strategy to try first |
| `strategy_priority` | `null` | Full order (overrides the global order and `prefer_strategy`) |
| `skip_auto_scroll` | `false` | No auto-scroll on single-content pages |
| `reject_resource_patterns` | `null` | Block matching browser requests, e.g. `["**/analytics/**"]` |

Built-in profiles cover `github.com`, `x.com` and `twitter.com` (with their `www.` and `mobile.` hosts); yours overrides only the fields you set.

### Browser Sessions

| `fetch.playwright` | Default | Description |
|--------|---------|-------------|
| `session_mode` | `"isolated"` | `isolated`: a new browser context per page; `domain_persistent`: reuse cookies and storage per domain within one run (one CLI run, one serve job, one MCP connection) |
| `session_ttl_seconds` | `600` | Persistent session lifetime (60–7200) |
| `attach` | `"off"` | `"off"`, `"fallback"`, or `"always"`: attach to a running local Chrome/Edge/Brave/Arc browser via `DevToolsActivePort` (`chrome://inspect/#remote-debugging`) to reuse its signed-in session and open tabs without exporting cookies or triggering macOS App Management prompts (when `"off"`, `browser::status()` / `GET /api/settings/browser` skips probing live browsers entirely; in macOS `Markitai.app`, reading Chrome/Edge's `DevToolsActivePort` requires macOS **Full Disk Access**; after updating an ad-hoc build, toggle macOS privacy switches off and back on if they still appear enabled) |

Headless browser sessions keep nothing between runs; by contrast, `fetch.playwright.attach` reuses your running browser's own profile (recorded as `fetch_strategy: "attach"`), and the macOS Desktop right-side embedded browser pane keeps an isolated persistent WebKit session (`WKWebsiteDataStore`) across runs—supporting automatic built-in browser fallback with in-place URL item recovery (`captured_html_retry`, recorded as `fetch_strategy: "builtin_browser"`, while failed, timed-out, or cancelled captures record structured `builtin_browser` failure attempts via `features.fetch_attempt_report` without falling back to the server on cancel), one-time interactive verification when a site presents a challenge, and selective Chrome/Chromium profile cookie import (Profile → Site → Import, listing all matching sites with an explicit `maxDomains: 64` per-import cap) with automatic session reuse on subsequent conversions. Automatic built-in browser fallback is enabled by default and can be toggled off in **Settings → Config → Built-in browser → Built-in browser auto-fallback** (stopping automatic site-refusal fallback and normal single/batch retry routing to the built-in browser while keeping manual **Extract in browser** available; **Reset to defaults** re-enables it). Sign-in cookies for headless runs go in `fetch.playwright.cookies` ([Configuration](./configuration.md#browser-settings)); network proxies are documented under [Proxies](./configuration.md#proxies).

## Static Fetching

- It identifies as `markitai/<version> (+https://github.com/Ynewtime/markitai)`, which sites such as Wikipedia serve where they refuse library agents. A 401 or 403 is retried once with desktop-browser headers; a connection cut before the request was sent is retried twice. Timeouts are not retried; `404` and `410` never trigger remote fallback.
- A PDF response (including authenticated browser downloads) streams straight into the native [PDF reader](./pdf.md#downloaded-pdfs) without being cached as HTML; another document type is converted by the URL's file extension.
- CSV, TSV, reStructuredText, Org, LaTeX and notebook text is read as a local file of that format is (a CSV becomes a table): by its type (`text/csv`, `text/tab-separated-values`, ...), or a `text/plain` response whose path ends in `.csv`, `.tsv`, `.rst`, `.org`, `.tex`, `.latex` or `.ipynb`, as raw-file hosts serve them. A `text/plain` response whose final URL path ends in `.htm` or `.html`, starts with an HTML doctype or root element, and ends with `</html>` is read as HTML; other plain text stays as written.
- Up to 10 redirects and `<meta refresh>` are followed; a response may be up to 500 MiB. markitai's own HTTP requests (pages, pictures, remote services) send no `Referer`, so a redirect never tells the next site the address, or a token in it, that it came from.

<details>
<summary>Character encodings and links</summary>

Decoding follows browsers: byte-order mark, `Content-Type` charset, `<meta charset>` in the first 1024 bytes, then detection. Legacy labels map as browsers do (`gb2312`/`gbk` → GB18030, `shift_jis` → Windows-31J, `iso-8859-1` → Windows-1252). Relative links and images resolve against the URL after redirects.

</details>

## How It Works

### Result validation

Empty or too-short content, HTTP-200 error pages, binary data mislabeled as text, login walls, verification pages (WeChat, Zhihu and others) and anti-bot or CAPTCHA pages (Cloudflare, Turnstile, reCAPTCHA, hCaptcha, Geetest, DataDome, PerimeterX, Incapsula, AWS WAF) fail and fall through to the next strategy (including when returned by a remote reader, so challenge pages are not saved as Markdown). The error then says what the site did and what to try.

### SPA learning

```mermaid
flowchart LR
  S[Static: page asks for JavaScript] --> B{"Browser reads it?"}
  B -->|yes| C[Domain learned] --> N[Browser first next time]
  B -->|no| K[Nothing learned]
```

Only this signal teaches the cache (not CAPTCHAs, login walls or network errors), and only HTML pages are checked. A domain leaves after 30 days without a hit; `markitai cache spa-domains` shows or clears them (at most 4,096).

### Page cache

Fetched HTML and text pages are cached for `cache.fetch_ttl_seconds` (24 hours); a page with `ETag` or `Last-Modified` is revalidated conditionally on every run regardless of TTL (`304` hits cache, usable `200` replaces it). Authenticated/private responses are excluded from shared caching. `--no-cache` skips the reads, and also asks Jina not to use its cache.
