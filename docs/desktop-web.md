# Markitai Web

Markitai Web (`dev.markitai.web`) is the native desktop app wrapping the [browser workbench](web-ui.md) and a bundled `markitai serve --supervised` server ([serve](serve.md#running-under-another-app)). Built in Go (`>= 1.27.3`, `mygo`) from a source checkout (not yet published on Releases; release dry runs build 7-day CI artifacts for all three platforms).

## Shared CLI state and desktop behavior

- **Shared `MARKITAI_HOME`:** Shares config, keys, models, browsers, and history with the CLI (one server per `MARKITAI_HOME`). macOS/Linux inherit login shell env (10 s cap, falls back to app env with log note); Windows inherits app/user env.
- **Dedicated port:** Picks and remembers a free loopback port in `23600..=23699` (never `3600`) with an app-private token; Access token and server-update pages are hidden.
- **Window UX:** Native Save dialogs (auto-append extension), **Export…** writes A4 PDF directly (white background even in dark mode), zoom (`Cmd/Ctrl` `+`/`-`/`0`), fullscreen (`F11` / View menu), external links open in default browser, language & theme sync with workbench Settings.
- **Quit safety:** Quits immediately when idle; prompts **Quit When Done** / **Stop and Quit** / **Cancel** if conversions are running/queued (crashed app lets server drain and exit).

## Building from source

Build on the target platform using a matching-version CLI archive (from GitHub Releases or `release_build.py cli`):

```sh
# macOS (Apple silicon, macOS 13+)
python3 scripts/desktop_web_build.py stage --archive markitai-v<version>-aarch64-apple-darwin.tar.gz --sums SHA256SUMS
python3 scripts/desktop_web_build.py build --platform darwin/arm64
open "desktop/web/build/darwin-arm64/Markitai Web.app"   # also writes .dmg
```

## Unsigned builds

Apps/installers are unsigned. On macOS, clear browser quarantine after verifying checksums:

```sh
xattr -d com.apple.quarantine markitai-web-<version>-arm64.dmg
xattr -dr com.apple.quarantine "/Applications/Markitai Web.app"
```

On Windows, choose **More info → Run anyway** on SmartScreen after verification.

## Linux

Requires x86-64, glibc `>= 2.28`, GTK 3, and WebKitGTK 4.1 (`libwebkit2gtk-4.1-0` / `webkit2gtk-4.1`):

```sh
python3 scripts/desktop_web_build.py stage --archive markitai-v<version>-x86_64-unknown-linux-gnu.tar.gz --sums SHA256SUMS
python3 scripts/desktop_web_build.py build --platform linux/amd64
sh desktop/web/build/linux-amd64/install.sh   # or sudo apt install ./desktop/web/build/linux-amd64/markitai-web_<version>_amd64.deb
```

Produces `markitai-web` + `.tar.gz`, `.deb`, `PKGBUILD`, and `install.sh` (`--uninstall` keeps settings). Menu entry ID is `dev.markitai.web.desktop`. Uses `xdg-desktop-portal` file chooser when available; injects drag-and-drop files via `markitai:drag` / `input[data-drop-input]` on WebKitGTK `>= 2.52`. On session `SIGTERM`, drains immediately without prompting (second `SIGTERM` stops at once).

## Windows

Requires Windows 10+ x86-64 with Edge WebView2 Runtime (built-in on Windows 11). First build downloads NSIS into `%LOCALAPPDATA%\mygo` if absent:

```powershell
python scripts/desktop_web_build.py stage --archive markitai-v<version>-x86_64-pc-windows-msvc.zip --sums SHA256SUMS
python scripts/desktop_web_build.py build --platform windows/amd64
desktop\web\build\windows-amd64\markitai-web-setup-<version>-amd64.exe
```

User-level installer targets `%LOCALAPPDATA%\Programs\Markitai Web` (requires empty folder for fresh install; updates in place; Settings → Apps uninstalls cleanly).

## Logs, paths and limits

| Platform | Settings & Server Log | Web Data |
|---|---|---|
| **macOS** | `~/Library/Logs/Markitai Web/serve.log` (+ `serve.previous.log`) | macOS WebKit app data |
| **Linux** | `~/.config/dev.markitai.web/logs/serve.log` | `~/.local/share/dev.markitai.web`, `~/.cache/dev.markitai.web` |
| **Windows** | `%APPDATA%\Markitai Web\logs\serve.log` | `%LOCALAPPDATA%\Markitai Web\WebView2` |

**Limits:** macOS Apple silicon, Linux x86-64, and Windows x86-64 only. No auto-updates (install a newer app; `markitai update` leaves the app's server alone).
