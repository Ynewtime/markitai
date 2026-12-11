# Markitai desktop app

Markitai (`dev.markitai.app`) is the native desktop app wrapping the [browser workbench](web-ui.md) and a bundled `markitai serve --supervised` server ([serve](serve.md#running-under-another-app)). Built in Go (`>= 1.27.3`, `mygo`) and published on GitHub Releases alongside CLI archives (`markitai-<version>-arm64.dmg`, `markitai-setup-<version>-amd64.exe`, `markitai_<version>_amd64.deb`, `markitai-<version>-linux-amd64.tar.gz`) with `SHA256SUMS`.

## Shared CLI state and desktop behavior

- **Shared `MARKITAI_HOME`:** Shares config, keys, models, browsers, and history with the CLI. Desktop (`--supervised`) and CLI (`markitai serve`) coexist on the same `MARKITAI_HOME` using separate scope locks (`.serve-desktop.lock` vs `.serve.lock`), upload markers, and startup recovery (duplicate CLI or duplicate desktop instances are still refused). macOS/Linux inherit login shell env (10 s cap, falls back to app env with log note); Windows inherits app/user env.
- **Dedicated port:** Picks and remembers a free loopback port in `23600..=23699` (never `3600`) with an app-private token; Access token and server-update pages are hidden.
- **Window UX:** Native Save dialogs (auto-append extension), **Export…** writes A4 PDF directly (white background even in dark mode), zoom (`Cmd/Ctrl` `+`/`-`/`0`), fullscreen (`F11` / View menu), macOS app menu **Check for Updates…** (checks latest release via `markitai:check-updates`, supports one-click **Update now** with `SHA256SUMS` and bundle verification + atomic replace/relaunch or DMG download when read-only, with native alert fallback), external links open in default browser, language & theme sync with workbench Settings.
- **Quit safety:** Quits immediately when idle; prompts **Quit When Done** / **Stop and Quit** / **Cancel** if conversions are running/queued (crashed app lets server drain and exit).

## Building from source

Build on the target platform using a matching-version CLI archive (from GitHub Releases or `release_build.py cli`):

```sh
# macOS (Apple silicon, macOS 13+)
python3 scripts/desktop_web_build.py stage --archive markitai-cli-v<version>-aarch64-apple-darwin.tar.gz --sums SHA256SUMS
python3 scripts/desktop_web_build.py build --platform darwin/arm64
open "desktop/web/build/darwin-arm64/Markitai.app"   # also writes markitai-<version>-arm64.dmg
```

## Unsigned builds

See [Code signing policy](code-signing-policy.md) for Windows signing provenance and privacy details. On macOS (not Apple-notarized), clear browser quarantine after verifying `SHA256SUMS`:

```sh
xattr -d com.apple.quarantine markitai-<version>-arm64.dmg
xattr -dr com.apple.quarantine "/Applications/Markitai.app"
```

On Windows, for unsigned builds prior to SignPath signing activation, verify `SHA256SUMS`, choose **Keep → Show more → Keep anyway** under Edge's **Delete** dropdown, then choose **More info → Run anyway** on Windows SmartScreen.

## Linux

Requires x86-64, glibc `>= 2.28`, GTK 3, and WebKitGTK 4.1 (`libwebkit2gtk-4.1-0` / `webkit2gtk-4.1`):

```sh
python3 scripts/desktop_web_build.py stage --archive markitai-cli-v<version>-x86_64-unknown-linux-gnu.tar.gz --sums SHA256SUMS
python3 scripts/desktop_web_build.py build --platform linux/amd64
sh desktop/web/build/linux-amd64/install.sh   # or sudo apt install ./desktop/web/build/linux-amd64/markitai_<version>_amd64.deb
```

Produces `markitai-desktop` (PATH-safe launcher that never shadows the `markitai` CLI), `markitai-<version>-linux-amd64.tar.gz`, `markitai_<version>_amd64.deb`, `PKGBUILD`, and `install.sh` (`--uninstall` keeps settings). Menu entry ID is `dev.markitai.app.desktop`. Uses `xdg-desktop-portal` file chooser when available; injects drag-and-drop files via `markitai:drag` / `input[data-drop-input]` on WebKitGTK `>= 2.52`. On session `SIGTERM`, drains immediately without prompting (second `SIGTERM` stops at once).

## Windows

Requires Windows 10+ x86-64 with Edge WebView2 Runtime (built-in on Windows 11). First build downloads NSIS into `%LOCALAPPDATA%\mygo` if absent:

```powershell
python scripts/desktop_web_build.py stage --archive markitai-cli-v<version>-x86_64-pc-windows-msvc.zip --sums SHA256SUMS
python scripts/desktop_web_build.py build --platform windows/amd64
desktop\web\build\windows-amd64\markitai-setup-<version>-amd64.exe
```

User-level installer targets `%LOCALAPPDATA%\Programs\Markitai` with `Markitai.exe` (requires empty folder for fresh install; updates in place; Settings → Apps uninstalls cleanly).

## Logs, paths and limits

| Platform | Settings & Server Log | Web Data |
|---|---|---|
| **macOS** | `~/Library/Logs/Markitai/serve.log` (+ `serve.previous.log`) | macOS WebKit app data |
| **Linux** | `~/.config/dev.markitai.app/logs/serve.log` | `~/.local/share/dev.markitai.app`, `~/.cache/dev.markitai.app` |
| **Windows** | `%APPDATA%\Markitai\logs\serve.log` | `%LOCALAPPDATA%\Markitai\WebView2` |

**Limits:** macOS Apple silicon, Linux x86-64, and Windows x86-64 only. In-app **Check for Updates…** self-update is available on macOS; on Linux and Windows, install newer packages from GitHub Releases (`markitai update` leaves the app's server alone).
