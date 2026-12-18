# URL fetching, browser rendering and fetch cache

Markitai fetches HTTP(S) URLs locally first (static HTTP → local Chrome/Chromium). For general URLs, third-party extraction services (`defuddle`, `jina`, `cloudflare`) run only when explicitly selected or explicitly consented; for public, non-credentialed X/Twitter status URLs gated behind X's unauthenticated login/age tombstone (`BlurredMediaTombstone`), `auto` may fall back to the public X mirror (`api.vxtwitter.com`) unless external fallbacks are disabled.

## Strategy order and remote fallback

Default strategy order (`fetch.strategy: "auto"`): **`static` → `playwright` (local browser)**, and **only when opted in**, `defuddle` → `jina` → `cloudflare` (requires credentials). Override globally with `fetch.policy.strategy_priority` / `max_strategy_hops` (default `5`), or per host with `fetch.domain_profiles."<host[:port]>"` (`prefer_strategy`, `strategy_priority`).

- **Explicit `fallback_patterns`:** Only a user-written `fetch.fallback_patterns` list puts matching hosts browser-first in CLI `auto` (the built-in default list is inactive; `serve`, `mcp`, and bindings ignore it).
- **Learned browser routing:** Domains repeatedly requiring JS rendering are recorded in `learned_spa_domains.db` so `auto` routes them straight to the local browser (`markitai cache spa-domains` to inspect/clear).
- **Local-only protection:** Loopback, private/link-local IPs, credential-bearing URLs, and hosts matching `fetch.policy.local_only_patterns` (plus `NO_PROXY` when `inherit_no_proxy: true`) are **never** sent to remote extraction services. User-token `serve` jobs never use remote services or fetch private network addresses.
- **X posts:** `x.com`/`twitter.com` status URLs use a fast native static reader (`<user>-status-<id>.md`). When X gates a public, non-credentialed status URL behind an unauthenticated login/age tombstone (`BlurredMediaTombstone`), `auto` falls back to the public X mirror (`api.vxtwitter.com`) with a non-fatal notice unless disabled (`fetch.remote_consent: never`, `--no-remote-fetch`, `MARKITAI_NO_REMOTE_FETCH`, local-only fallback, `local_only_patterns`/`NO_PROXY`, configured `fetch.playwright.cookies`, or user-token `serve` jobs). Explicit remote strategies (`-s defuddle|jina|cloudflare`) never silently send the URL to `api.vxtwitter.com`. When disabled or unavailable, Markitai returns a login refusal pointing to `x.com` cookies (`fetch.playwright.cookies` with `-s playwright`) or `-s defuddle` / `fetch.remote_consent`.
- **Downloaded PDFs:** Static, `auto`, and authenticated browser PDF responses stream directly into the native [PDF pipeline](pdf.md#downloaded-pdfs) without being cached as HTML.

### Consent

| `fetch.remote_consent` | `auto` fallback | Explicit `-s defuddle\|jina\|cloudflare` | `fetch.strategy` set to remote |
|---|---|---|---|
| Built-in default (`always`, unwritten) | **Never** for general URLs (stays local; public X status login tombstones may use `api.vxtwitter.com` unless opted out) | Runs | Runs |
| Explicitly written `always` | Runs (one-time disclosure per `MARKITAI_HOME`) | Runs | Runs |
| `ask` | Prompts once/run on TTY (skipped if non-TTY or `-q`) | Runs | Prompts on TTY; refused if non-TTY |
| `never`, or `--no-remote-fetch` / `MARKITAI_NO_REMOTE_FETCH=1` | Never | Refused (`--no-remote-fetch` falls back locally on CLI if allowed) | Refused |

In `mcp` and language bindings, `auto` never falls back to general remote extraction services (`defuddle`, `jina`, `cloudflare`); public, non-credentialed X status login tombstones follow the same `api.vxtwitter.com` fallback and opt-out rules above.

### Remote readings that are refusals

Remote services (`defuddle`, `jina`, `cloudflare`) that return a site's verification, login, or anti-bot challenge page (e.g. Zhihu `安全验证`, Cloudflare challenge, HTTP 403) are treated as failed readings—not saved as Markdown—and fail over cleanly.

## Remote services

| Service | Endpoint & Auth | Key Config |
|---|---|---|
| **defuddle** | `GET https://defuddle.md/<percent-encoded-URL>` (no key; Markdown + frontmatter; cached up to 5 min upstream) | `fetch.defuddle.{timeout: 30, rpm: 20}` |
| **jina** | `GET https://r.jina.ai/<URL>` (`Accept: application/json`, optional bearer `fetch.jina.api_key` or `JINA_API_KEY`; `--no-cache` sends `X-No-Cache: true`) | `fetch.jina.{timeout: 30, rpm: 20, no_cache, target_selector, wait_for_selector}` |
| **cloudflare** | `POST https://api.cloudflare.com/client/v4/accounts/<id>/browser-rendering/content` (`fetch.cloudflare.api_token` + `account_id`, or `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID`) | `fetch.cloudflare.{timeout: 30000, wait_until, cache_ttl, convert_enabled}` |

- **Cloudflare file backend (`-b cloudflare`):** Uploads supported files to Cloudflare Workers AI `toMarkdown` in your account. Unsupported formats and `--ocr`/`--screenshot` runs stay native. Requires explicit per-request consent in `serve`; external charges are excluded from LLM cost subtotals.

## Failures, retries and redirects

- **Retries:** Only transient peer-cutoff connection/TLS drops retry (twice). HTTP status codes (`401`, `403`, `404`, `410`, `429`, `5xx`) report immediately; `404`/`410` never trigger remote fallback.
- **Redirects & redaction:** Follows bounded HTTP redirects; logs and errors redact credentials and secret-looking query/path tokens.
- **Character encodings:** Honors HTTP `Content-Type` charset, HTML `<meta charset>`, valid UTF-8 override, then East Asian / Windows-1252 detection ([formats](formats.md#text-encodings)).
- **Raw HTML downloads** — A `text/plain` response is read as HTML when the final URL path ends in `.htm` or `.html`, the file starts with an HTML doctype or root element, and it ends with `</html>`. Literal examples in plain-text files stay readable as text.

An HTTP success status can accompany an error page. The static and local browser readers check for a matching error title, heading and short standard message. Pages with their own article text or code examples are excluded from this check. Static downloads also check for binary data mislabeled as text. See [downloaded PDFs](pdf.md#downloaded-pdfs) for PDF detection.

## Pages that need JavaScript

`-s static` detects empty/JS-shell pages and fails with a hint to use `-s playwright` or `-s auto` (which automatically switches to the local browser).

## Sites that refuse automated clients

| Sites | Default `auto` | Workaround |
|---|---|---|
| Juejin, CSDN, Jianshu, cnblogs, SegmentFault, sspai, 36Kr, Huxiu, InfoQ, V2EX, dev.to, GitHub, HN, Weibo articles | Static works | Dedicated [site readers](html.md#reading-sites) clean markup |
| WeChat (`mp.weixin.qq.com`), Bilibili opus/columns, OSCHINA, Yuque, public Notion | Local browser works | Handled automatically by `auto` when Chrome is installed |
| Zhihu, Douban, Toutiao, Reddit, Quora, Stack Overflow, Hashnode, Medium | Refused (anti-bot / login) | Save HTML from your browser (not MHTML) and convert locally, or configure your own signed-in cookies with `-s playwright` |

### Your own cookies, for the local browser

Point `fetch.playwright.cookies` at a JSON cookie file (Netscape/Playwright format) for authenticated `-s playwright` fetches. Cookies are never sent to static HTTP or remote services.

## Browser fetching

Local browser fetching drives Chrome/Chromium over CDP directly in Rust (no Node or Python Playwright runtime):

- **Sessions & screenshots:** `fetch.playwright.{timeout: 30000, wait_for: "domcontentloaded", extra_wait_ms: 3000, session_mode: "isolated", session_ttl_seconds: 600}`. Long-page screenshots tile automatically (`name.full.jpg`, `name.full--1.jpg`, …).
- **Auth & PDFs:** Supports browser HTTP credentials and streams authenticated PDF responses into the native PDF reader retaining `playwright` metadata.
- **Limits:** Runs with Chromium's sandbox enabled (Linux refuses running as root; use a non-root user in containers). Never solves CAPTCHAs or impersonates human interaction.

## Browser installation

Discovery order: `MARKITAI_BROWSER_EXECUTABLE` → managed install under `MARKITAI_HOME/browsers/native` → system Chrome/Chromium → `PLAYWRIGHT_BROWSERS_PATH` caches.

- `markitai doctor` probes launch (cached 7 days in `doctor-chromium-launch.json`; macOS `.app` bundles check `--version` only; Windows tolerates slow first-launch AV scans).
- `markitai doctor --fix` downloads Google's official Chrome for Testing headless shell (macOS/Linux arm64/x64, Windows x86/x64; Windows ARM64 unsupported) directly in Rust with file locking, redirect rejection, size bounds (`1 MiB` manifest, `512 MiB` archive, `1.5 GiB` / `16,384` entries expanded), CDP launch self-test, and atomic receipt publication. An explicit broken `MARKITAI_BROWSER_EXECUTABLE` is not silently replaced.

## Extracted-page cache

| Saved state | Next fetch behavior |
|---|---|
| No validator, age `< fetch_ttl_seconds` | Serve cached Markdown without HTTP request |
| No validator, expired or TTL `0` | Fetch fresh and update cache |
| Has `ETag` or `Last-Modified` | Send conditional request (`If-None-Match`/`If-Modified-Since`) regardless of TTL; `304` hits cache, usable `200` replaces it, error retries unconditionally |

Controls: `cache.enabled` (`true`), `cache.no_cache` (`false`), `cache.no_cache_patterns` (`[]`), `cache.fetch_ttl_seconds` (`86400`), `cache.global_dir` (`~/.markitai`), `cache.max_size_bytes` (`512 MiB`). Authenticated/private responses are excluded from shared caching.

## Proxies

Reads `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`, and `NO_PROXY` (upper or lowercase) with `http://`, `https://`, `socks5://`, or `socks5h://` endpoints across static fetches, model API/discovery requests, runtime downloads, and local browser launches. In Markitai's own HTTP clients, `socks5://` resolves DNS locally while `socks5h://` resolves DNS remotely through the proxy; in the local browser, Chromium's `socks5://` (used for both `socks5://` and `socks5h://`) always resolves DNS remotely through the proxy. Proxy variables are forwarded to official subscription CLIs (`codex`, `claude`, `copilot`, `cursor-agent`, `agy`): `codex` and `agy` receive all supported proxy schemes, whereas Node-based runtimes (`claude`, `copilot`, `cursor-agent`) receive only `http(s)` proxy values (plus `NO_PROXY`/`no_proxy`) and omit `socks*://` values. When no environment proxy is set, Markitai falls back to the OS manual HTTP(S) proxy or, if none is enabled, manual SOCKS5 proxy (`socks5h://`; on Windows, a `ProxyServer` `socks=` entry is mapped to `socks5h://`, so SOCKS4-only proxies are unsupported); PAC/WPAD scripts are intentionally ignored (set an environment or manual OS proxy instead). Behind a corporate/TUN proxy or custom root CA, set `SSL_CERT_FILE` or `SSL_CERT_DIR` if TLS handshakes fail.
