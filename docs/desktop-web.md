---
website: false
---

# Markitai desktop app

Markitai (`dev.markitai.app`) is the native desktop app wrapping the [browser workbench](web-ui.md) and a bundled `markitai serve --supervised` server. Built as a native C11/ObjC shell (`desktop/native/`) and published on GitHub Releases alongside CLI archives (`markitai-<version>-arm64.dmg`, `markitai-<version>-amd64.msi`, `markitai_<version>_amd64.deb`, `markitai-<version>-linux-amd64.tar.gz`) with `SHA256SUMS`.

## Shared CLI state and desktop behavior

- **Shared `MARKITAI_HOME`:** Shares config, keys, models, browsers, and history with the CLI. Desktop (`--supervised`) and CLI (`markitai serve`) coexist on the same `MARKITAI_HOME` using separate scope locks (`.serve-desktop.lock` vs `.serve.lock`), upload markers, and startup recovery (duplicate CLI or duplicate desktop instances are still refused). macOS/Linux inherit login shell env (10 s cap, falls back to app env with log note); Windows inherits app/user env.
- **Dedicated port:** Picks and remembers a free loopback port in `23600..=23699` (never `3600`) with an app-private token; Access token and server-update pages are hidden.
- **Window UX:** Native Save dialogs (auto-append extension), **Export…** writes A4 PDF directly (white background even in dark mode), zoom (`Cmd/Ctrl` `+`/`-`/`0`), fullscreen (`F11` / View menu), macOS app menu **Check for Updates…** (checks latest release via `markitai:check-updates`, supports one-click **Update now** with `SHA256SUMS` and bundle verification + atomic replace/relaunch or DMG download when read-only, with native alert fallback), external links open in default browser, language & theme sync with workbench Settings.
- **macOS built-in browser, relay banner & cookies:** Persists right-side embedded browser settings in `NSUserDefaults` (`MarkitaiRelayDomains`, `MarkitaiOpenWebPageMode`, and `MarkitaiRelayAutoFallback`, default `YES`; mirrored to `localStorage` via `GetDesktopPrefs` / `SetDesktopPref`, using in-memory `ephemeralPrefs` in E2E builds) under **Settings → Config → Built-in browser** (separate from **Web fetching**, where local Chromium attach diagnostics stay hidden and `browser::status()` skips probing when `fetch.playwright.attach` is `off`). Disabling the **Built-in browser auto-fallback** switch stops automatic site-refusal fallback and normal single/batch retry routing to the built-in browser while keeping manual **Extract in browser** available (**Reset to defaults** restores it and `macAuthAck`). Inside the native relay pane (`mw_macos_app.m`), a 32pt inline status/verification banner sits between the toolbar and `WKWebView` (shrinking webView height rather than overlaying web content) to show localized verification prompts (`OpenRelay` optional 4th arg `reason="verification_required"`) and extraction/invalid-URL errors (replacing silent `NSBeep()` and silent invalid-URL drops); all `markitai:relay-state` and `markitai:desktop-capture` events carry `navGen` (with immediate `navGen++` & close deduplication, `CloseRelay` `operationId` matching, manual address-bar navigation detaching `retry` identity, and legacy `markitai:relay-pane` removed). Chrome/Chromium cookie import (`mw_macos_cookies.m`) lists all matching sites without truncation and enforces an explicit `maxDomains: 64` cap returning `too_many_domains` instead of silently truncating.
- **Supervised server protocol (`markitai serve --supervised`):** Requires `MARKITAI_SERVE_TOKEN` (incompatible with `--no-auth`), opens no browser, suppresses token/URL stdout lines, sets `Capabilities.supervised: true`, and disables user tokens, token regeneration (`409 token_disabled`), `/api/me/*` (`403 user_token_required`), and update routes (`409 update_unavailable`). Reads line commands on stdin: `drain` or EOF drains active jobs and saves history (like `SIGTERM`); `now` kills external subprocesses immediately and exits `129` (in-flight items mark `interrupted` on next start).
- **Quit safety:** Quits immediately when idle; prompts **Quit When Done** / **Stop and Quit** / **Cancel** if conversions are running/queued (crashed app lets server drain and exit).

## Building from source

Build on the target platform using a matching CLI archive built from the same checkout (`python3 scripts/release_build.py cli`, or a matching GitHub Release archive when building a tagged release; `stage` verifies both `--version` and the supervised readiness handshake):

```sh
# macOS (Apple silicon, macOS 14+)
python3 scripts/desktop_web_build.py stage --archive markitai-cli-v<version>-aarch64-apple-darwin.tar.gz --sums SHA256SUMS
python3 scripts/desktop_web_build.py build --platform darwin/arm64
open "desktop/native/build/darwin-arm64/Markitai.app"   # also writes markitai-<version>-arm64.dmg
```

## Unsigned builds

Release packages have no Windows Authenticode or Apple Developer ID signature and are not Apple-notarized (macOS desktop bundles carry only an ad hoc `codesign -s -` signature; see [Code signing policy](code-signing-policy.md) for build provenance and privacy details). On macOS, clear browser quarantine after verifying `SHA256SUMS`:

```sh
xattr -d com.apple.quarantine markitai-<version>-arm64.dmg
xattr -dr com.apple.quarantine "/Applications/Markitai.app"
```

On Windows, verify `SHA256SUMS` (and optionally GitHub build provenance attestations), choose **Keep → Show more → Keep anyway** under Edge's **Delete** dropdown, then choose **More info → Run anyway** on Windows SmartScreen.

## Linux

Requires x86-64, glibc `>= 2.28`, GTK 3, and WebKitGTK 4.1 (`libwebkit2gtk-4.1-0` / `webkit2gtk-4.1`):

```sh
python3 scripts/desktop_web_build.py stage --archive markitai-cli-v<version>-x86_64-unknown-linux-gnu.tar.gz --sums SHA256SUMS
python3 scripts/desktop_web_build.py build --platform linux/amd64
sh desktop/native/build/linux-amd64/install.sh   # or sudo apt install ./desktop/native/build/linux-amd64/markitai_<version>_amd64.deb
```

Produces `markitai-desktop` (PATH-safe launcher that never shadows the `markitai` CLI), `markitai-<version>-linux-amd64.tar.gz`, `markitai_<version>_amd64.deb`, `PKGBUILD`, and `install.sh` (`--uninstall` keeps settings). Menu entry ID is `dev.markitai.app.desktop`. Uses `xdg-desktop-portal` file chooser when available; injects drag-and-drop files via `markitai:drag` / `input[data-drop-input]` on WebKitGTK `>= 2.52`. On session `SIGTERM`, drains immediately without prompting (second `SIGTERM` stops at once).

## Windows

Requires Windows 10+ x86-64 with Edge WebView2 Runtime (built-in on Windows 11). Building from source requires Visual Studio C++ Build Tools (MSVC `cl`) and WiX Toolset v5 (`dotnet tool install --global wix --version 5.0.2` plus `WixToolset.UI.wixext/5.0.2` and `WixToolset.Util.wixext/5.0.2`):

```powershell
python scripts/desktop_web_build.py stage --archive markitai-cli-v<version>-x86_64-pc-windows-msvc.zip --sums SHA256SUMS
python scripts/desktop_web_build.py build --platform windows/amd64
msiexec /i desktop\native\build\windows-amd64\markitai-<version>-amd64.msi
```

Per-user multi-language (`en-US` / `zh-CN` / `ja-JP`) MSI installer defaults to `%LOCALAPPDATA%\Programs\Markitai Desktop` with `Markitai.exe` (keeping a separate directory from standalone CLI installs under `%LOCALAPPDATA%\Programs\markitai`; no UAC prompt required). Upgrades preserve previous custom directories unless overridden via `INSTALLFOLDER`, verified legacy NSIS installations migrate transactionally inside Windows Installer, and uninstall runs cleanly through Settings → Apps.

## Logs, paths and limits

| Platform | Settings & Server Log | Web Data |
|---|---|---|
| **macOS** | `~/Library/Logs/Markitai/serve.log` (+ `serve.previous.log`) | macOS WebKit app data |
| **Linux** | `~/.config/dev.markitai.app/logs/serve.log` | `~/.local/share/dev.markitai.app`, `~/.cache/dev.markitai.app` |
| **Windows** | `%APPDATA%\Markitai\logs\serve.log` | `%LOCALAPPDATA%\Markitai\WebView2` |

**Limits:** macOS Apple silicon, Linux x86-64, and Windows x86-64 only. In-app **Check for Updates…** self-update is available on macOS; on Linux and Windows, install newer packages from GitHub Releases (`markitai update` leaves the app's server alone).
