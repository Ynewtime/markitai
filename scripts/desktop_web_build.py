#!/usr/bin/env python3
"""Build Markitai desktop app (desktop/native/) around a released markitai CLI.

  stage --archive PATH [--sums SHA256SUMS]
        Replace the Git-ignored desktop/native/resources/ with the archive's
        markitai, at <goos>-<goarch>/bin/, and the archive's attribution under
        licenses/markitai/. With --sums the archive's SHA-256 must be the one
        SHA256SUMS lists.
  build --platform darwin/arm64|linux/amd64|windows/amd64 [--e2e]
        Build the staged app in desktop/native/build/<goos>-<goarch>/:
        Markitai.app and markitai-<version>-arm64.dmg for macOS; the
        markitai-desktop executable with bin/ and licenses/ beside it,
        markitai_<version>_amd64.deb,
        markitai-<version>-linux-amd64.tar.gz with install.sh, and a
        PKGBUILD for Linux, each installing the desktop entry as
        dev.markitai.app.desktop and linking markitai-desktop in PATH (so it
        never shadows the CLI markitai binary); Markitai.exe with bin/ and
        licenses/ beside it and the WiX v5 MSI installer
        markitai-<version>-amd64.msi for Windows. --e2e makes the automation
        build with the e2e control socket, without the disk image, the
        installer or the Linux packages, in desktop/native/build/e2e/, for
        scripts/desktop_web_e2e.py: with its own identifier (".e2e" added),
        so it keeps no web view data where an installed Markitai does.
  vet   Validate app metadata and WiX XML, compile and run desktop/native/core
        unit tests, and compile-check both release and e2e native shells on the
        current host platform (macOS, Linux, or Windows).
  archive-key
        Sixteen hex digits naming what a CLI archive of HEAD is built from
        (ARCHIVE_SOURCES): the workflow's cache keeps an archive under them,
        so a commit that changes none of those files builds no new one.

The input is a release-shaped CLI archive (`release_build.py cli`, or the
GitHub release's); nothing here downloads. The app's version is the
workspace's: `release_build.py prepare-version` writes desktop/native/app.json,
and stage refuses an archive when Cargo.toml, app.json and the archive name
disagree. No artifact may be named like a CLI archive (markitai-cli-v...),
which the CLI's updater and setup scripts match.
"""
from pathlib import Path
import argparse
import ctypes
import hashlib
import http.client
import io
import json
import lzma
import os
import platform as host
import plistlib
import re
import secrets
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import threading
import time
import tomllib
import uuid
import xml.etree.ElementTree as ET
import zlib

from ci_packages import build_windows_version_res
from cli_documentation import DOCUMENTATION_PATHS
from package_cli_target import workspace_version
from release_build import TARGETS, archive_attribution, archive_name, extract_release_archive

ROOT = Path(__file__).resolve().parents[1]
# What `release_build.py cli` makes an archive from: the Rust workspace with the crates it vendors and
# the files outside it that it compiles in, the attribution and the guides the archive carries, and the
# scripts that build it. A directory ends in "/". Crate integration test trees and `tests/` are excluded
# (keeping `crates/markitai-core/tests/fixtures/config_defaults.json` in scope) so test-only edits reuse
# the cached CLI archive.
ARCHIVE_SOURCES = (".gitattributes", "Cargo.lock", "Cargo.toml", "LICENSE", "NOTICE", "crates/", "docs/schema/",
                   "licenses/", "scripts/", "vendor/", *DOCUMENTATION_PATHS)
ARCHIVE_SOURCE_ALLOW = frozenset(("crates/markitai-core/tests/fixtures/config_defaults.json",))
# Paths no archive is built with: script tests, desktop app scripts, setup scripts, and crate integration tests.
NOT_ARCHIVE_SOURCES = re.compile(r"scripts/(test_[^/]*\.py|desktop_web_[^/]*\.py|install/.*)|crates/[^/]+/tests/.*")
# Unified native C11/ObjC desktop shell across macOS, Linux, and Windows.
APP_DIR = "desktop/native"
APP_CONFIG = "app.json"
NATIVE_CORE_SOURCES = (
    "core/mw_lifecycle.c",
    "core/mw_messages.c",
    "core/mw_view.c",
    "core/mw_router.c",
    "core/mw_look.c",
    "core/mw_json.c",
    "core/mw_memory.c",
    "core/mw_port.c",
    "core/mw_env.c",
    "core/mw_http.c",
    "core/mw_sidecar.c",
    "core/mw_instance.c",
)
NATIVE_MACOS_SOURCES = (
    "macos/mw_macos_app.m",
    "macos/mw_macos_cookies.m",
    "macos/main_macos.m",
)
NATIVE_MACOS_E2E_SOURCES = (
    "macos/mw_macos_e2e.m",
)
NATIVE_MACOS_FRAMEWORKS = ("Cocoa", "WebKit", "CoreFoundation", "UniformTypeIdentifiers", "Security")
NATIVE_MACOS_LIBS = ("sqlite3",)
NATIVE_LINUX_SOURCES = (
    "linux/mw_gtk_dyn.c",
    "linux/mw_linux_app.c",
    "linux/main_linux.c",
)
NATIVE_LINUX_E2E_SOURCES = (
    "linux/mw_linux_e2e.c",
)
NATIVE_WINDOWS_SOURCES = (
    "windows/mw_windows_app.c",
    "windows/main_windows.c",
)
NATIVE_WINDOWS_E2E_SOURCES = (
    "windows/mw_windows_e2e.c",
)
NATIVE_WINDOWS_CORE_LIBS = (
    "advapi32.lib",
    "ws2_32.lib",
    "iphlpapi.lib",
    "bcrypt.lib",
)
NATIVE_WINDOWS_APP_LIBS = (
    "user32.lib",
    "gdi32.lib",
    "dwmapi.lib",
    "ole32.lib",
    "shell32.lib",
    "shlwapi.lib",
    "comctl32.lib",
    *NATIVE_WINDOWS_CORE_LIBS,
)
# Platform -> release target; the platform, "/" made "-", names the staged
# resource directory (resources/darwin-arm64) and build folder.
PLATFORMS = {
    "darwin/arm64": "aarch64-apple-darwin",
    "darwin/amd64": "x86_64-apple-darwin",
    "linux/amd64": "x86_64-unknown-linux-gnu",
    "linux/arm64": "aarch64-unknown-linux-gnu",
    "windows/amd64": "x86_64-pc-windows-msvc",
    "windows/arm64": "aarch64-pc-windows-msvc",
}
# Built and verified on CI; the others stage and compile only.
SHIPPED = {"darwin/arm64", "linux/amd64", "windows/amd64"}
CLI_ASSET_PREFIX = "markitai-cli-v"
# What stage records beside the resources.
STAMP = ".stage.json"
# Minimum supervised readiness handshake protocol required by desktop/native/core:
# port-bearing ready pipe (`ready <port>\n`) + unauthenticated X-Markitai-Challenge/Proof.
HANDSHAKE_PROTOCOL = 2
# Suffix added to the app's identifier in --e2e builds.
E2E_IDENTIFIER = ".e2e"
# APP_DIR/app.json's name, slug (which names the artifacts), Linux command (distinct from CLI
# `markitai` so PATH symlinks never shadow it), and identifier (window class & desktop entry ID).
APP_NAME = "Markitai"
SLUG = "markitai"
LINUX_COMMAND = "markitai-desktop"
APP_ID = "dev.markitai.app"
# Fixed UUID namespace for deterministic per-user WiX license component GUIDs (matches UpgradeCode).
WIX_COMPONENT_NAMESPACE = uuid.UUID("c5b2e9a4-7d31-4e8b-9f12-6a8c4b1d3e72")
WIX_CULTURES = (("en-US", "1033"), ("zh-CN", "2052"), ("ja-JP", "1041"))
# Localized and desktop-integration keys written to Linux .desktop entries.
ENTRY_KEYS = {"Comment[zh_CN]": "把文档和网页转换为 Markdown",
              "Keywords": "Markdown;PDF;Word;PowerPoint;Excel;convert;", "StartupNotify": "true"}
# The Debian package's long description.
DEB_DESCRIPTION = ("Markitai opens the markitai workbench in a window of its own. The markitai bundled with it "
                   "serves the workbench on this computer and converts documents, web pages and images to "
                   "Markdown, as the CLI of the same version does.")
# What the Debian package recommends beside its dependencies, GTK 3 and WebKitGTK: the SVG loader GTK
# draws the icons of its own file chooser with (Recent, the new folder button, the path's arrows). GTK's
# package only recommends it too, so a system that has GTK without it gets it with the app.
DEB_RECOMMENDS = "librsvg2-common"


def archive_source(path):
    """Whether the tracked file `path` is one a CLI archive is built from."""
    if path in ARCHIVE_SOURCE_ALLOW:
        return True
    return (any(path.startswith(source) if source.endswith("/") else path == source for source in ARCHIVE_SOURCES)
            and not NOT_ARCHIVE_SOURCES.fullmatch(path))


def sources_key(listing):
    """Sixteen hex digits of the archive sources in `git ls-tree -r -z`'s `listing`: each one's mode, blob and path."""
    entries = sorted(entry for entry in listing.split(b"\0")
                     if entry and archive_source(entry.split(b"\t", 1)[1].decode("utf-8", "surrogateescape")))
    return hashlib.sha256(b"\n".join(entries)).hexdigest()[:16]


def archive_key(root=ROOT):
    """`sources_key` of HEAD. An archive kept under it records the commit it was built at, which is
    the one that last changed a source and need not be HEAD."""
    return sources_key(subprocess.run(["git", "ls-tree", "-r", "-z", "HEAD"], cwd=root, check=True,
                                      capture_output=True).stdout)


def resources_dir(platform):
    return platform.replace("/", "-")


def program_name(platform):
    return "markitai.exe" if platform.startswith("windows/") else "markitai"


def versions(root):
    """(Cargo workspace version, desktop/native/app.json version)."""
    cargo = workspace_version((root / "Cargo.toml").read_text(encoding="utf-8"))
    app = json.loads((root / APP_DIR / APP_CONFIG).read_text(encoding="utf-8"))["version"]
    return cargo, app


def app_version(root):
    cargo, app = versions(root)
    if cargo != app:
        raise SystemExit(f"{APP_DIR}/{APP_CONFIG} says {app}, Cargo.toml {cargo}; "
                         f"run release_build.py prepare-version or fix {APP_DIR}/{APP_CONFIG}")
    return app


def archive_platform(archive, version):
    """The platform whose release archive of `version` is named like `archive`."""
    for platform, target in PLATFORMS.items():
        if archive.name == archive_name(version, target):
            return platform
    raise SystemExit(f"{archive.name} is not a markitai {version} release archive "
                     f"(expected {archive_name(version, PLATFORMS['darwin/arm64'])} or another target's)")


def check_sum(archive, sums):
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    for line in sums.read_text(encoding="utf-8").splitlines():
        listed, _, name = line.partition(" ")
        if name.lstrip(" *") == archive.name:
            if listed != digest:
                raise SystemExit(f"{archive.name}: SHA-256 {digest} differs from {sums.name}'s {listed}")
            return
    raise SystemExit(f"{sums.name} does not list {archive.name}")


def host_platform():
    system = {"Darwin": "darwin", "Linux": "linux", "Windows": "windows"}.get(host.system())
    machine = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "amd64", "AMD64": "amd64"}.get(host.machine())
    return f"{system}/{machine}"


def probe_version(program, version):
    """`markitai --version` must name `version`; run with its own HOME and MARKITAI_HOME."""
    with tempfile.TemporaryDirectory() as work:
        environment = dict(os.environ, HOME=work, USERPROFILE=work, APPDATA=work, LOCALAPPDATA=work, TEMP=work,
                           TMP=work, MARKITAI_HOME=str(Path(work) / "state"), MARKITAI_LANG="en")
        try:
            result = subprocess.run([str(program), "--version"], capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=60, env=environment, cwd=work)
        except subprocess.TimeoutExpired:
            raise SystemExit(f"{program} --version did not answer within 60 s") from None
    printed = result.stdout.strip()
    if printed != f"markitai {version}":
        stderr = result.stderr.strip()[-2000:]
        raise SystemExit(f"{program} --version printed {printed!r} and exited {result.returncode}, "
                         f"not 'markitai {version}'" + (f"\n{stderr}" if stderr else ""))


def probe_supervised_handshake(program):
    """Verify the staged CLI supports the supervised ready-pipe + challenge-proof handshake."""
    token = secrets.token_hex(32)
    challenge = secrets.token_hex(32)
    expected_proof = hashlib.sha256(f"markitai-ready-v1:{token}:{challenge}".encode("ascii")).hexdigest()
    with tempfile.TemporaryDirectory() as work:
        environment = dict(os.environ, HOME=work, USERPROFILE=work, APPDATA=work, LOCALAPPDATA=work, TEMP=work,
                           TMP=work, MARKITAI_HOME=str(Path(work) / "state"), MARKITAI_LANG="en",
                           MARKITAI_NO_UPDATE_CHECK="1", MARKITAI_SERVE_TOKEN=token)
        environment.pop("MARKITAI_READY_FD", None)
        environment.pop("MARKITAI_READY_HANDLE", None)
        r_fd, w_fd = os.pipe()
        popen_kwargs = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
                        "env": environment, "cwd": work}
        if os.name == "nt":
            import msvcrt
            w_handle = msvcrt.get_osfhandle(w_fd)
            os.set_handle_inheritable(w_handle, True)
            si = subprocess.STARTUPINFO()
            si.lpAttributeList = {"handle_list": [w_handle]}
            popen_kwargs["startupinfo"] = si
            popen_kwargs["close_fds"] = True
            environment["MARKITAI_READY_HANDLE"] = str(w_handle)
        else:
            popen_kwargs["pass_fds"] = (w_fd,)
            environment["MARKITAI_READY_FD"] = str(w_fd)

        proc = None
        buf = bytearray()

        def reader():
            try:
                with os.fdopen(r_fd, "rb") as stream:
                    data = stream.read(128)
                    if data:
                        buf.extend(data)
            except OSError:
                pass

        read_thread = threading.Thread(target=reader, daemon=True)
        try:
            proc = subprocess.Popen(
                [str(program), "serve", "--supervised", "--host", "127.0.0.1", "--port", "0", "--no-open"],
                **popen_kwargs,
            )
            os.close(w_fd)
            w_fd = -1
            read_thread.start()
            read_thread.join(timeout=15)
            if read_thread.is_alive():
                raise SystemExit(
                    f"{program} did not signal the supervised ready pipe within 15 s "
                    f"(required handshake protocol {HANDSHAKE_PROTOCOL}); "
                    "build the CLI from this checkout with `python3 scripts/release_build.py cli`"
                )
            line = bytes(buf).decode("ascii", errors="replace")
            if not line.endswith("\n"):
                raise SystemExit(
                    f"{program} closed the ready pipe without `ready <port>\\n` (got {line!r}); "
                    "build the CLI from this checkout with `python3 scripts/release_build.py cli`"
                )
            body = line[:-1].removesuffix("\r")
            if not body.startswith("ready ") or not body[6:].isdigit() or body[6:].startswith("0"):
                raise SystemExit(f"{program} emitted invalid ready signal {line!r}")
            port = int(body[6:])
            if port < 1 or port > 65535:
                raise SystemExit(f"{program} emitted out-of-range ready port {port}")

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("GET", "/api/capabilities", headers={"X-Markitai-Challenge": challenge})
                resp = conn.getresponse()
                resp.read()
                got_proof = resp.getheader("X-Markitai-Proof") or ""
            finally:
                conn.close()
            if resp.status != 401 or got_proof != expected_proof:
                raise SystemExit(
                    f"{program} failed supervised readiness proof check (status={resp.status}, "
                    f"proof present={bool(got_proof)}); "
                    "build the CLI from this checkout with `python3 scripts/release_build.py cli`"
                )
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=15)
        finally:
            if w_fd >= 0:
                os.close(w_fd)
            if proc is not None:
                if proc.poll() is None:
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
            if read_thread.is_alive():
                read_thread.join(timeout=2)


def stage(archive, sums=None, *, root=ROOT, host_system=None):
    """Replace desktop/native/resources with the archive's program and attribution notices. The new
    resources are made apart and replace the old ones only once complete."""
    version = app_version(root)
    platform = archive_platform(archive, version)
    if sums is not None:
        check_sum(archive, sums)
    resources = root / APP_DIR / "resources"
    with tempfile.TemporaryDirectory() as work:
        staged = Path(work) / "resources"
        extracted = Path(work) / "archive"
        extract_release_archive(archive, extracted)
        name = program_name(platform)
        program = staged / resources_dir(platform) / "bin" / name
        program.parent.mkdir(parents=True)
        shutil.copyfile(extracted / name, program)
        program.chmod(0o755)
        if (host_system or host_platform()) == platform:
            probe_version(program, version)
            probe_supervised_handshake(program)
        for relative, data in archive_attribution(archive).items():
            path = staged / "licenses/markitai" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        stamp = {"version": version, "platform": platform, "archive": archive.name,
                 "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                 "handshake": HANDSHAKE_PROTOCOL}
        (staged / STAMP).write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")
        if resources.exists():
            shutil.rmtree(resources)
        shutil.move(staged, resources)
    print(f"Staged markitai {version} for {platform} in {resources.relative_to(root)}")
    return stamp


def check_artifacts(names):
    taken = sorted(name for name in names if name.startswith(CLI_ASSET_PREFIX))
    if taken:
        raise SystemExit(f"Markitai's artifacts must not be named like CLI archives ({CLI_ASSET_PREFIX}...): "
                         + ", ".join(taken))


def deb_version(version):
    """Debian version of `version`: a pre-release sorts before its release with "~"."""
    release, dash, pre = version.removeprefix("v").partition("-")
    return (release + ("~" + pre.replace("-", ".") if dash else "")).replace("+", "~")


def msi_version(version):
    """3-part numeric Windows Installer ProductVersion for `version` (e.g. 1.2.3-rc.1 -> 1.2.3)."""
    match = re.match(r"^v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$", version)
    if not match:
        raise SystemExit(f"Unsupported version for Windows MSI ProductVersion: {version}")
    major, minor, build_num = (int(part) for part in match.groups())
    if major > 255 or minor > 255 or build_num > 65535:
        raise SystemExit(f"Version {version} exceeds Windows Installer limits (255.255.65535)")
    return f"{major}.{minor}.{build_num}"


def layout(platform, version):
    """What `build` writes to APP_DIR/build/<goos>-<goarch>/ for `platform`: the app as it runs,
    its markitai relative to that directory, and the packages, with the files they are made from,
    that only a release build keeps."""
    goos, goarch = platform.split("/")
    program = program_name(platform)
    if goos == "darwin":
        return f"{APP_NAME}.app", f"{APP_NAME}.app/Contents/Resources/bin/{program}", {
            f"{SLUG}-{version}-{goarch}.dmg"}
    if goos == "linux":
        return LINUX_COMMAND, f"bin/{program}", {
            f"{SLUG}_{deb_version(version)}_{goarch}.deb", f"{SLUG}-{version}-linux-{goarch}.tar.gz",
            "install.sh", "PKGBUILD", f"{SLUG}-256x256.png", f"{SLUG}-512x512.png"}
    if goos == "windows":
        return f"{APP_NAME}.exe", f"bin/{program}", {f"{SLUG}-{version}-{goarch}.msi"}
    raise SystemExit(f"No app layout for {platform}")


def read_ar(data, where):
    """The (header, body) members of an ar archive, as a Debian package is."""
    if not data.startswith(b"!<arch>\n"):
        raise SystemExit(f"{where} is not an ar archive")
    members, at = [], 8
    while at < len(data):
        header = data[at:at + 60]
        size = int(header[48:58])
        members.append((header, data[at + 60:at + 60 + size]))
        at += 60 + size + size % 2
    return members


def write_ar(members):
    out = bytearray(b"!<arch>\n")
    for header, body in members:
        out += header[:48] + str(len(body)).encode().ljust(10) + header[58:60] + body
        if len(body) % 2:
            out += b"\n"
    return bytes(out)


def run_cmd(command, cwd=None, environment=None):
    print("+ " + " ".join(str(part) for part in command), flush=True)
    result = subprocess.run([str(part) for part in command], cwd=cwd, env=environment, check=False,
                            text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise SystemExit(f"{' '.join(str(part) for part in command)} exited {result.returncode}")


def macos_clang_command(root, platform, output, e2e=False, min_version="14.0"):
    """`clang` invocation compiling the native macOS C11/ObjC Markitai binary."""
    _, goarch = platform.split("/")
    clang_arch = {"arm64": "arm64", "amd64": "x86_64"}[goarch]
    native = root / APP_DIR
    sources = [native / rel for rel in NATIVE_CORE_SOURCES + NATIVE_MACOS_SOURCES]
    if e2e:
        sources += [native / rel for rel in NATIVE_MACOS_E2E_SOURCES]
    cmd = [
        "clang",
        "-target", f"{clang_arch}-apple-macos{min_version}",
        "-Os",
        "-fobjc-arc",
        "-Wall", "-Wextra", "-Werror",
        f"-I{native / 'core'}",
        f"-I{native / 'macos'}",
    ]
    if e2e:
        cmd.append("-DMARKITAI_E2E=1")
    else:
        cmd += ["-flto", "-Wl,-dead_strip"]
    cmd += [str(s) for s in sources]
    for fw in NATIVE_MACOS_FRAMEWORKS:
        cmd += ["-framework", fw]
    for lib in NATIVE_MACOS_LIBS:
        cmd += [f"-l{lib}"]
    cmd += ["-o", str(output)]
    return cmd


def make_icns(png_path, icns_path):
    """Build AppIcon.icns from a 1024x1024 PNG using macOS sips + iconutil."""
    sizes = [
        ("icon_16x16.png", 16), ("icon_16x16@2x.png", 32),
        ("icon_32x32.png", 32), ("icon_32x32@2x.png", 64),
        ("icon_128x128.png", 128), ("icon_128x128@2x.png", 256),
        ("icon_256x256.png", 256), ("icon_256x256@2x.png", 512),
        ("icon_512x512.png", 512), ("icon_512x512@2x.png", 1024),
    ]
    with tempfile.TemporaryDirectory() as work:
        iconset = Path(work) / "AppIcon.iconset"
        iconset.mkdir()
        for name, px in sizes:
            subprocess.run(["sips", "-z", str(px), str(px), str(png_path), "--out", str(iconset / name)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns_path)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def macos_info_plist(config, version, e2e=False):
    """Build Contents/Info.plist dict matching app.json metadata."""
    name = config["name"]
    identifier = config["identifier"] + (E2E_IDENTIFIER if e2e else "")
    macos = config.get("macos", {})
    min_ver = macos.get("minimumSystemVersion", "14.0")
    plist = {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": name,
        "CFBundleExecutable": name,
        "CFBundleIconFile": "AppIcon.icns",
        "CFBundleIdentifier": identifier,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": name,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": version,
        "LSMinimumSystemVersion": min_ver,
        "NSHighResolutionCapable": True,
        "NSHumanReadableCopyright": config.get("copyright", ""),
        "NSPrincipalClass": "NSApplication",
        "NSSupportsAutomaticGraphicsSwitching": True,
    }
    plist.update(macos.get("infoPlist", {}))
    return plist


def _run_retrying_busy(cmd, attempts=5):
    for attempt in range(attempts):
        res = subprocess.run([str(p) for p in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0:
            return
        combined = (res.stdout + res.stderr).lower()
        if attempt + 1 < attempts and ("resource busy" in combined or "temporarily unavailable" in combined):
            time.sleep(1.5 * (attempt + 1))
            continue
        raise SystemExit(f"{' '.join(str(p) for p in cmd)} exited {res.returncode}:\n{res.stderr or res.stdout}")


# UDIF chunk types inside a `blkx` (`mish`) partition table.
_UDIF_ULMO = 0x80000008
_UDIF_DATA_TYPES = {0x00000001, 0x80000004, 0x80000005, 0x80000006, 0x80000007}


def repack_ulmo_dmg(src_path, dst_path, max_sectors=8192, preset=6):
    """Coalesce adjacent 1 MiB ULMO (XZ) UDIF chunks into larger chunks (up to
    `max_sectors` 512-byte sectors, default 4 MiB — DiskImages2's limit) using
    pure LZMA2 (`CHECK_NONE`), shrinking the DMG by ~280 KiB with identical
    partition bytes and checksums."""
    data = Path(src_path).read_bytes()
    if len(data) < 512 or data[-512:-508] != b"koly":
        return False
    koly = bytearray(data[-512:])
    xml_off, xml_len = struct.unpack(">QQ", koly[216:232])
    if xml_off + xml_len > len(data) - 512:
        return False
    plist = plistlib.loads(data[xml_off:xml_off + xml_len])
    blkx_entries = plist.get("resource-fork", {}).get("blkx")
    if not blkx_entries:
        return False
    new_data = bytearray()
    for entry in blkx_entries:
        blkx = entry.get("Data")
        if not isinstance(blkx, (bytes, bytearray)) or len(blkx) < 204 or blkx[:4] != b"mish":
            return False
        base_off = struct.unpack(">Q", blkx[24:32])[0]
        count = struct.unpack(">I", blkx[200:204])[0]
        if len(blkx) < 204 + count * 40:
            return False
        chunks = [struct.unpack(">IIQQQQ", blkx[204 + i * 40:204 + (i + 1) * 40]) for i in range(count)]
        new_chunks = []
        i = 0
        while i < len(chunks):
            kind, comment, s_start, s_cnt, c_off, c_len = chunks[i]
            if kind == _UDIF_ULMO:
                run_start, run_sectors, run_raw = s_start, 0, bytearray()
                while i < len(chunks) and chunks[i][0] == _UDIF_ULMO:
                    _, _, st, sc, co, cl = chunks[i]
                    if run_sectors > 0 and (st != run_start + run_sectors or run_sectors + sc > max_sectors):
                        break
                    abs_off = base_off + co
                    run_raw.extend(lzma.decompress(data[abs_off:abs_off + cl]))
                    run_sectors += sc
                    i += 1
                comp = lzma.compress(bytes(run_raw), format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE, preset=preset)
                out_off = len(new_data)
                new_data.extend(comp)
                new_chunks.append((_UDIF_ULMO, comment, run_start, run_sectors, out_off, len(comp)))
            elif kind in _UDIF_DATA_TYPES:
                abs_off = base_off + c_off
                raw_chunk = data[abs_off:abs_off + c_len]
                out_off = len(new_data)
                new_data.extend(raw_chunk)
                new_chunks.append((kind, comment, s_start, s_cnt, out_off, len(raw_chunk)))
                i += 1
            else:
                if c_len != 0:
                    return False
                new_chunks.append((kind, comment, s_start, s_cnt, 0, 0))
                i += 1
        new_blkx = bytearray(blkx[:200])
        struct.pack_into(">Q", new_blkx, 24, 0)
        new_blkx.extend(struct.pack(">I", len(new_chunks)))
        for ch in new_chunks:
            new_blkx.extend(struct.pack(">IIQQQQ", *ch))
        entry["Data"] = bytes(new_blkx)
    xml_bytes = plistlib.dumps(plist, fmt=plistlib.FMT_XML)
    new_xml_off = len(new_data)
    struct.pack_into(">QQ", koly, 24, 0, new_xml_off)
    df_crc_type, df_crc_bits = struct.unpack(">II", koly[80:88])
    if (df_crc_type, df_crc_bits) == (2, 32):
        struct.pack_into(">I", koly, 88, zlib.crc32(new_data) & 0xFFFFFFFF)
    elif df_crc_type != 0:
        return False
    struct.pack_into(">QQ", koly, 216, new_xml_off, len(xml_bytes))
    Path(dst_path).write_bytes(bytes(new_data) + xml_bytes + bytes(koly))
    return True


def make_macos_dmg(app_bundle, dmg_path, volume_name):
    """Build a read-only ULMO (LZMA) APFS DMG containing Markitai.app and /Applications symlink."""
    with tempfile.TemporaryDirectory() as work:
        src = Path(work) / "src"
        src.mkdir()
        shutil.copytree(app_bundle, src / app_bundle.name, symlinks=True)
        (src / "Applications").symlink_to("/Applications")
        if dmg_path.exists():
            dmg_path.unlink()
        created = False
        if shutil.which("diskutil"):
            res = subprocess.run(
                ["diskutil", "image", "create", "from", "--format", "ULMO",
                 "--volumeName", volume_name, str(src), str(dmg_path)],
                capture_output=True, text=True)
            if res.returncode == 0 and dmg_path.is_file():
                created = True
            else:
                dmg_path.unlink(missing_ok=True)
        if not created:
            rw = Path(work) / "rw.dmg"
            _run_retrying_busy(["hdiutil", "create", "-volname", volume_name, "-srcfolder", str(src),
                                "-fs", "APFS", "-format", "UDRW", "-ov", str(rw)])
            _run_retrying_busy(["hdiutil", "convert", str(rw), "-format", "ULMO", "-ov", "-o", str(dmg_path)])
        # Coalesce 1 MiB ULMO chunks up to DiskImages2's 4 MiB limit (falling back to 2 MiB
        # or keeping the original DMG if `hdiutil verify` rejects a larger chunk on an older OS).
        for max_sectors in (8192, 4096):
            repacked = Path(work) / f"repacked-{max_sectors}.dmg"
            if (repack_ulmo_dmg(dmg_path, repacked, max_sectors=max_sectors)
                    and repacked.stat().st_size < dmg_path.stat().st_size
                    and subprocess.run(["hdiutil", "verify", str(repacked)],
                                       capture_output=True).returncode == 0):
                shutil.move(str(repacked), str(dmg_path))
                break


def macos_sign_identity(sign_identity=None, *, e2e=False, env=None):
    """Resolve the macOS codesign identity: CLI arg > MARKITAI_MACOS_SIGN_IDENTITY > ad-hoc ('-').

    E2E builds always stay ad-hoc so automated runs never touch user keychains.
    """
    if e2e:
        return "-"
    source = sign_identity
    if source is None:
        source = (os.environ if env is None else env).get("MARKITAI_MACOS_SIGN_IDENTITY", "")
    cleaned = str(source).strip()
    return cleaned or "-"


def macos_codesign_command(target, identity="-", *, is_bundle=False, is_dmg=False):
    """Build the codesign command for a macOS Mach-O binary, .app bundle, or .dmg.

    Developer ID Application identities automatically enable Hardened Runtime and
    secure timestamps (required for Apple notarization) and avoid deprecated `--deep`
    so nested executables keep their own signatures. Local self-signed dev identities
    and ad-hoc (`-`) stay offline-friendly with no timestamp server roundtrip.
    """
    ident = (identity or "-").strip() or "-"
    is_dev_id = ident.startswith("Developer ID Application:")
    cmd = ["codesign", "--force"]
    if is_dmg:
        if is_dev_id:
            cmd.append("--timestamp")
    elif is_dev_id:
        cmd.extend(["--options", "runtime", "--timestamp"])
    elif is_bundle:
        cmd.append("--deep")
    cmd.extend(["--sign", ident, str(target)])
    return cmd


def build_macos_native(platform, version, e2e, root, out, *, sign_identity=None):
    """Compile and package the native macOS C/ObjC Markitai.app (and ULMO .dmg when not e2e)."""
    app_dir = root / APP_DIR
    config = json.loads((app_dir / APP_CONFIG).read_text(encoding="utf-8"))
    app_name = config["name"]
    min_ver = config.get("macos", {}).get("minimumSystemVersion", "14.0")
    goarch = platform.split("/")[1]
    identity = macos_sign_identity(sign_identity, e2e=e2e)

    out.mkdir(parents=True, exist_ok=True)
    bundle = out / f"{app_name}.app"
    contents = bundle / "Contents"
    macos_dir = contents / "MacOS"
    res_dir = contents / "Resources"
    bin_dir = res_dir / "bin"
    macos_dir.mkdir(parents=True)
    bin_dir.mkdir(parents=True)

    exe_path = macos_dir / app_name
    run_cmd(macos_clang_command(root, platform, exe_path, e2e=e2e, min_version=min_ver), cwd=root)
    if not e2e:
        run_cmd(["strip", "-x", str(exe_path)])
    exe_path.chmod(0o755)

    (contents / "PkgInfo").write_bytes(b"APPL????")
    plist = macos_info_plist(config, version, e2e=e2e)
    (contents / "Info.plist").write_bytes(plistlib.dumps(plist, fmt=plistlib.FMT_XML, sort_keys=True))

    icon_src = (app_dir / config["icon"]).resolve()
    icns_path = res_dir / "AppIcon.icns"
    if icon_src.is_file():
        make_icns(icon_src, icns_path)

    staged_res = app_dir / "resources"
    staged_cli = staged_res / resources_dir(platform) / "bin" / program_name(platform)
    bundled_cli = bin_dir / program_name(platform)
    shutil.copyfile(staged_cli, bundled_cli)
    bundled_cli.chmod(0o755)
    # Sign the nested CLI with native 16 KiB arm64 page hashes before signing the outer bundle
    # (Apple `ld` emits 4 KiB ad-hoc hashes ~147 KiB larger, and `--deep` skips `Resources/bin/`).
    run_cmd(macos_codesign_command(bundled_cli, identity))

    staged_licenses = staged_res / "licenses" / "markitai"
    if staged_licenses.is_dir():
        shutil.copytree(staged_licenses, res_dir / "licenses" / "markitai")

    run_cmd(macos_codesign_command(bundle, identity, is_bundle=True))

    if not e2e:
        dmg_path = out / f"{SLUG}-{version}-{goarch}.dmg"
        make_macos_dmg(bundle, dmg_path, app_name)
        if identity.startswith("Developer ID Application:"):
            run_cmd(macos_codesign_command(dmg_path, identity, is_dmg=True))


def linux_cc_command(root, output, e2e=False, cc=None):
    """C11 compiler invocation for the native dlopen GTK3/WebKitGTK Linux Markitai binary."""
    compiler = cc or shutil.which("cc") or shutil.which("gcc") or "clang"
    native = root / APP_DIR
    sources = [native / rel for rel in NATIVE_CORE_SOURCES + NATIVE_LINUX_SOURCES]
    if e2e:
        sources += [native / rel for rel in NATIVE_LINUX_E2E_SOURCES]
    cmd = [
        compiler,
        "-std=c11",
        "-Os",
        "-Wall", "-Wextra", "-Werror",
        f"-I{native / 'core'}",
        f"-I{native / 'linux'}",
    ]
    if e2e:
        cmd.append("-DMARKITAI_E2E=1")
    else:
        cmd += ["-flto", "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections"]
    cmd += [str(s) for s in sources]
    cmd += ["-ldl", "-lpthread", "-lm", "-o", str(output)]
    return cmd


def _png_chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)


def resize_rgba_png(src_path, dst_path, target_size):
    """Downscale an 8-bit RGBA PNG (such as desktop/icon.png) to target_size x target_size in pure Python."""
    raw = src_path.read_bytes()
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        shutil.copyfile(src_path, dst_path)
        return
    pos, width, height, depth, color_type = 8, 0, 0, 0, 0
    idat = bytearray()
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos:pos + 4])[0]
        kind = raw[pos + 4:pos + 8]
        body = raw[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, depth, color_type = struct.unpack(">IIBB", body[:10])
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
    if depth != 8 or color_type != 6 or width <= 0 or height <= 0:
        shutil.copyfile(src_path, dst_path)
        return
    if width == target_size and height == target_size:
        shutil.copyfile(src_path, dst_path)
        return
    bpp = 4
    stride = width * bpp
    inflated = zlib.decompress(bytes(idat))
    rows = []
    prev = bytearray(stride)
    idx = 0
    for _ in range(height):
        flt = inflated[idx]
        idx += 1
        cur = bytearray(inflated[idx:idx + stride])
        idx += stride
        if flt == 1:
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        rows.append(cur)
        prev = cur

    out_scanlines = bytearray()
    for dy in range(target_size):
        sy0 = (dy * height) // target_size
        sy1 = max(sy0 + 1, ((dy + 1) * height) // target_size)
        out_scanlines.append(0)
        for dx in range(target_size):
            sx0 = (dx * width) // target_size
            sx1 = max(sx0 + 1, ((dx + 1) * width) // target_size)
            count = (sy1 - sy0) * (sx1 - sx0)
            r = g = b = a = 0
            for sy in range(sy0, sy1):
                row = rows[sy]
                for sx in range(sx0, sx1):
                    off = sx * 4
                    r += row[off]
                    g += row[off + 1]
                    b += row[off + 2]
                    a += row[off + 3]
            out_scanlines.extend((r // count, g // count, b // count, a // count))
    ihdr = struct.pack(">IIBBBBB", target_size, target_size, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(bytes(out_scanlines), 9)) + _png_chunk(b"IEND", b"")
    dst_path.write_bytes(png)


def linux_desktop_entry(config, exec_cmd):
    """Full Linux .desktop entry including localized comment, keywords, StartupNotify and StartupWMClass."""
    linux = config["linux"]
    categories = ";".join(linux["categories"]) + ";"
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        f"Name={config['name']}",
        f"Comment={linux['comment']}",
        "Comment[zh_CN]=" + ENTRY_KEYS["Comment[zh_CN]"],
        f"Exec={exec_cmd}",
        f"Icon={SLUG}",
        f"Categories={categories}",
        "Terminal=false",
        f"Keywords={ENTRY_KEYS['Keywords']}",
        f"StartupNotify={ENTRY_KEYS['StartupNotify']}",
        f"StartupWMClass={APP_ID}",
    ]
    return "\n".join(lines) + "\n"


def _build_gnu_tar(entries, compression="gz", owner="root"):
    """Build a GNU-format tar (.tar.gz or .tar.xz) from (name, mode, body_or_none_or_symlink) tuples."""
    out = io.BytesIO()
    writer_args = {"compresslevel": 9} if compression == "gz" else {"preset": 6}
    mtime = int(os.environ.get("SOURCE_DATE_EPOCH", "1790000000"))
    with tarfile.open(fileobj=out, mode=f"w:{compression}", format=tarfile.GNU_FORMAT, **writer_args) as tar:
        for name, mode, data in entries:
            info = tarfile.TarInfo(name)
            info.mode = mode
            info.mtime = mtime
            info.uname = owner
            info.gname = owner
            info.uid = 0
            info.gid = 0
            if data is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            elif isinstance(data, str):
                info.type = tarfile.SYMTYPE
                info.linkname = data
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def _ar_header(name, size):
    return f"{name:<16}{1790000000:<12}{0:<6}{0:<6}{'100644':<8}{size:<10}`\n".encode("ascii")


def _walk_tree_entries(base_dir, prefix="", executables: set[str] | None = None):
    """Yield sorted (tar_name, mode, bytes_or_None) for every directory and file under base_dir."""
    exec_paths = executables or set()
    entries = []
    for path in sorted(base_dir.rglob("*")):
        rel = path.relative_to(base_dir).as_posix()
        tname = f"{prefix}{rel}"
        if path.is_dir():
            entries.append((tname, 0o755, None))
        elif path.is_file():
            is_exec = (rel in exec_paths) or (os.name != "nt" and bool(path.stat().st_mode & 0o111))
            mode = 0o755 if is_exec else 0o644
            entries.append((tname, mode, path.read_bytes()))
    return entries


def linux_install_sh(config, version, goarch):
    """Self-contained POSIX install.sh installing/uninstalling the Linux .tar.gz beside it."""
    app_name = config["name"]
    archive = f"{SLUG}-{version}-linux-{goarch}.tar.gz"
    return (
        "#!/bin/sh\n"
        "set -eu\n\n"
        f"app_name='{app_name}'\n"
        f"name='{SLUG}'\n"
        f"cmd_name='{LINUX_COMMAND}'\n"
        f"archive_name='{archive}'\n\n"
        "fail() {\n"
        '\techo "install.sh: $*" >&2\n'
        "\texit 1\n"
        "}\n\n"
        "main() {\n"
        '\tlinux "$@"\n'
        "}\n\n"
        "linux() {\n"
        '\tapp_dir="$HOME/.local/$name.app"\n'
        '\tbin_dir="$HOME/.local/bin"\n'
        '\tdata_home="${XDG_DATA_HOME:-$HOME/.local/share}"\n'
        f'\tdesktop_file="$data_home/applications/{APP_ID}.desktop"\n'
        '\tmime_file="$data_home/mime/packages/$name.xml"\n'
        '\tif [ "${1:-}" = --uninstall ]; then\n'
        "\t\tuninstall\n"
        "\t\treturn\n"
        "\tfi\n"
        "\tscript_dir=$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\n"
        '\tif [ -n "${MARKITAI_ARCHIVE:-}" ]; then\n'
        '\t\tarchive="$MARKITAI_ARCHIVE"\n'
        '\t\t[ "$(basename -- "$archive")" = "$archive_name" ] || fail "unexpected archive name: $archive"\n'
        "\telse\n"
        '\t\tarchive="$script_dir/$archive_name"\n'
        "\tfi\n"
        '\t[ -f "$archive" ] || fail "archive not found: $archive"\n'
        '\tif [ -L "$app_dir" ] || ( [ -e "$app_dir" ] && [ ! -d "$app_dir" ] ); then\n'
        '\t\tfail "refusing to replace non-directory path: $app_dir"\n'
        "\tfi\n"
        '\tif [ -d "$app_dir" ] && [ -n "$(ls -A "$app_dir" 2>/dev/null)" ] && [ ! -f "$app_dir/.markitai-installed" ] && [ ! -f "$app_dir/$cmd_name" ]; then\n'
        '\t\tfail "refusing to replace unmanaged directory: $app_dir"\n'
        "\tfi\n"
        '\tif [ -e "$bin_dir/$cmd_name" ] && [ ! -L "$bin_dir/$cmd_name" ]; then\n'
        '\t\tfail "refusing to overwrite non-symlink command: $bin_dir/$cmd_name"\n'
        "\tfi\n"
        '\tmkdir -p "$HOME/.local" "$bin_dir" "$data_home/applications"\n'
        '\tstage_dir="$app_dir.new.$$"\n'
        '\tbackup_dir="$app_dir.old.$$"\n'
        '\trm -rf "$stage_dir" "$backup_dir"\n'
        '\tmkdir -p "$stage_dir"\n'
        '\tif ! tar -xzf "$archive" -C "$stage_dir"; then\n'
        '\t\trm -rf "$stage_dir"\n'
        '\t\tfail "failed to extract archive: $archive"\n'
        "\tfi\n"
        '\tif [ ! -f "$stage_dir/$cmd_name" ] || [ ! -f "$stage_dir/bin/markitai" ]; then\n'
        '\t\trm -rf "$stage_dir"\n'
        '\t\tfail "archive is missing expected binaries"\n'
        "\tfi\n"
        '\tchmod +x "$stage_dir/$cmd_name" "$stage_dir/bin/markitai"\n'
        '\tprintf "%s\\n" "$archive_name" > "$stage_dir/.markitai-installed"\n'
        "\thad_prev=0\n"
        '\tif [ -e "$app_dir" ]; then\n'
        '\t\tif ! mv "$app_dir" "$backup_dir"; then\n'
        '\t\t\trm -rf "$stage_dir"\n'
        '\t\t\tfail "failed to back up existing installation"\n'
        "\t\tfi\n"
        "\t\thad_prev=1\n"
        "\tfi\n"
        '\tif ! mv "$stage_dir" "$app_dir"; then\n'
        '\t\trm -rf "$stage_dir"\n'
        '\t\tif [ "$had_prev" -eq 1 ]; then\n'
        '\t\t\tmv "$backup_dir" "$app_dir" || true\n'
        "\t\tfi\n"
        '\t\tfail "failed to install into $app_dir"\n'
        "\tfi\n"
        '\tif [ "$had_prev" -eq 1 ]; then\n'
        '\t\trm -rf "$backup_dir"\n'
        "\tfi\n"
        '\tln -sfn "$app_dir/$cmd_name" "$bin_dir/$cmd_name"\n'
        '\tif [ -f "$app_dir/$name.desktop" ]; then\n'
        "\t\tsed -e \"s|^Exec=.*|Exec=\\\"$app_dir/$cmd_name\\\"|\" "
        "-e \"s|^Icon=.*|Icon=$app_dir/$name.png|\" "
        '"$app_dir/$name.desktop" > "$desktop_file"\n'
        "\tfi\n"
        "\tupdate_databases\n"
        '\techo "Installed $app_name in $app_dir."\n'
        "}\n\n"
        "uninstall() {\n"
        '\t[ ! -L "$app_dir" ] && [ -d "$app_dir" ] || fail "$app_name is not installed in $app_dir"\n'
        '\tif [ -n "$(ls -A "$app_dir" 2>/dev/null)" ] && [ ! -f "$app_dir/.markitai-installed" ] && [ ! -f "$app_dir/$cmd_name" ]; then\n'
        '\t\tfail "refusing to remove unmanaged directory: $app_dir"\n'
        "\tfi\n"
        '\tif [ -L "$bin_dir/$cmd_name" ] && [ "$(readlink "$bin_dir/$cmd_name" 2>/dev/null || true)" = "$app_dir/$cmd_name" ]; then\n'
        '\t\trm -f "$bin_dir/$cmd_name"\n'
        "\tfi\n"
        '\tif [ -f "$desktop_file" ] && grep -qF "$app_dir/" "$desktop_file"; then\n'
        '\t\trm -f "$desktop_file" "$mime_file"\n'
        "\tfi\n"
        '\trm -rf "$app_dir"\n'
        "\tupdate_databases\n"
        "\t# update-desktop-database, as install.sh ran it, made the cache; with no entry left that\n"
        "\t# lists a type, it holds only its header.\n"
        '\tcache="$data_home/applications/mimeinfo.cache"\n'
        "\tif [ -f \"$cache\" ] && [ \"$(cat \"$cache\")\" = '[MIME Cache]' ]; then\n"
        '\t\trm -f "$cache"\n'
        "\tfi\n"
        '\techo "Uninstalled $app_name. Its settings and data are still in place."\n'
        "}\n\n"
        "update_databases() {\n"
        "\tif command -v update-desktop-database >/dev/null 2>&1; then\n"
        '\t\tupdate-desktop-database "$data_home/applications" >/dev/null 2>&1 || true\n'
        "\tfi\n"
        "}\n\n"
        'main "$@"\n'
    )


def build_linux_native(platform, version, e2e, root, out):
    """Compile and package the native C11 dlopen GTK3/WebKitGTK Markitai for Linux."""
    app_dir = root / APP_DIR
    config = json.loads((app_dir / APP_CONFIG).read_text(encoding="utf-8"))
    linux = config["linux"]
    maintainer = linux.get("maintainer", "")
    if not re.fullmatch(r"[^<>\n]+ <[^<>@\s]+@[^<>\s]+>", maintainer):
        raise SystemExit(f"linux.maintainer is not 'Name <email>': set linux.maintainer of {APP_DIR}/{APP_CONFIG}")
    with open(root / "Cargo.toml", "rb") as file:
        pkg = tomllib.load(file)["workspace"]["package"]
    licence = pkg.get("license")
    if not licence:
        license_file = pkg.get("license-file")
        if license_file:
            spdx = re.search(r"^SPDX-License-Identifier:\s*(\S+)", (root / license_file).read_text(encoding="utf-8"), re.M)
            licence = spdx.group(1) if spdx else "custom"
        else:
            raise SystemExit("The root Cargo.toml has neither [workspace.package].license nor license-file")
    goarch = platform.split("/")[1]
    arch_map = {"amd64": "x86_64", "arm64": "aarch64"}

    out.mkdir(parents=True, exist_ok=True)
    exe_path = out / LINUX_COMMAND
    run_cmd(linux_cc_command(root, exe_path, e2e=e2e), cwd=root)
    if not e2e and shutil.which("strip"):
        run_cmd(["strip", "--strip-all", str(exe_path)])
    exe_path.chmod(0o755)

    staged_res = app_dir / "resources"
    staged_cli = staged_res / resources_dir(platform) / "bin" / program_name(platform)
    bin_dir = out / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    bundled_cli = bin_dir / program_name(platform)
    shutil.copyfile(staged_cli, bundled_cli)
    bundled_cli.chmod(0o755)

    staged_licenses = staged_res / "licenses" / "markitai"
    if staged_licenses.is_dir():
        shutil.copytree(staged_licenses, out / "licenses" / "markitai")
    else:
        (out / "licenses" / "markitai").mkdir(parents=True, exist_ok=True)

    icon_src = (app_dir / config["icon"]).resolve()
    app_icon = out / f"{SLUG}.png"
    if icon_src.is_file():
        shutil.copyfile(icon_src, app_icon)
    else:
        app_icon.write_bytes(b"")

    (out / f"{SLUG}.desktop").write_text(linux_desktop_entry(config, LINUX_COMMAND), encoding="utf-8")

    if e2e:
        return

    icons = {}
    for size in (256, 512):
        icon_out = out / f"{SLUG}-{size}x{size}.png"
        if icon_src.is_file():
            resize_rgba_png(icon_src, icon_out, size)
        else:
            icon_out.write_bytes(b"")
        icons[f"{size}x{size}"] = icon_out.read_bytes()

    # Build .tar.gz archive (GNU tar format)
    app_entries = _walk_tree_entries(out, executables={LINUX_COMMAND, f"bin/{program_name(platform)}"})
    archive_name_str = f"{SLUG}-{version}-linux-{goarch}.tar.gz"
    tar_entries = [(name, mode, body) for name, mode, body in app_entries
                   if name not in {f"{SLUG}-256x256.png", f"{SLUG}-512x512.png"}]
    archive_bytes = _build_gnu_tar(tar_entries, compression="gz", owner="")
    (out / archive_name_str).write_bytes(archive_bytes)

    # Write install.sh
    install_path = out / "install.sh"
    install_path.write_text(linux_install_sh(config, version, goarch), encoding="utf-8")
    install_path.chmod(0o755)

    # Build .deb (ar archive with control.tar.gz + data.tar.xz in GNU tar format)
    installed_entry_bytes = linux_desktop_entry(config, f"/opt/{SLUG}/{LINUX_COMMAND}").encode("utf-8")
    deb_data = [
        ("./opt", 0o755, None),
        (f"./opt/{SLUG}", 0o755, None),
    ]
    for name, mode, body in tar_entries:
        if name in (f"{SLUG}.desktop", f"{SLUG}.png"):
            continue
        deb_data.append((f"./opt/{SLUG}/{name}", mode, body))
    deb_data += [
        ("./usr", 0o755, None),
        ("./usr/bin", 0o755, None),
        (f"./usr/bin/{LINUX_COMMAND}", 0o777, f"../../opt/{SLUG}/{LINUX_COMMAND}"),
        ("./usr/share", 0o755, None),
        ("./usr/share/applications", 0o755, None),
        (f"./usr/share/applications/{APP_ID}.desktop", 0o644, installed_entry_bytes),
        ("./usr/share/icons", 0o755, None),
        ("./usr/share/icons/hicolor", 0o755, None),
    ]
    for sz, body in icons.items():
        deb_data += [
            (f"./usr/share/icons/hicolor/{sz}", 0o755, None),
            (f"./usr/share/icons/hicolor/{sz}/apps", 0o755, None),
            (f"./usr/share/icons/hicolor/{sz}/apps/{SLUG}.png", 0o644, body),
        ]
    data_xz = _build_gnu_tar(deb_data, compression="xz", owner="root")

    total_bytes = sum(len(body) for _, _, body in deb_data if isinstance(body, bytes))
    installed_kib = max(1, (total_bytes + 1023) // 1024)
    md5sums = "".join(
        f"{hashlib.md5(body).hexdigest()}  {name.removeprefix('./')}\n"
        for name, _, body in deb_data if isinstance(body, bytes)
    ).encode("utf-8")
    description = "".join(f" {line}\n" for line in textwrap.wrap(DEB_DESCRIPTION, 76))
    control_txt = (
        f"Package: {SLUG}\n"
        f"Version: {deb_version(version)}\n"
        f"Architecture: {goarch}\n"
        f"Maintainer: {maintainer}\n"
        f"Installed-Size: {installed_kib}\n"
        "Depends: libgtk-3-0 | libgtk-3-0t64, libwebkit2gtk-4.1-0\n"
        f"Recommends: {DEB_RECOMMENDS}\n"
        "Section: utils\n"
        "Priority: optional\n"
        f"Description: {linux['comment']}\n"
        f"{description}"
    ).encode("utf-8")
    control_gz = _build_gnu_tar([("./control", 0o644, control_txt), ("./md5sums", 0o644, md5sums)],
                                compression="gz", owner="root")
    deb_bin = b"2.0\n"
    deb_bytes = write_ar([
        (_ar_header("debian-binary", len(deb_bin)), deb_bin),
        (_ar_header("control.tar.gz", len(control_gz)), control_gz),
        (_ar_header("data.tar.xz", len(data_xz)), data_xz),
    ])
    (out / f"{SLUG}_{deb_version(version)}_{goarch}.deb").write_bytes(deb_bytes)

    # Write PKGBUILD (Arch pkgver forbids '-', so prerelease hyphens normalize to '.')
    arch_pkgver = version.replace("-", ".")
    quoted_entry = installed_entry_bytes.decode("utf-8").replace("'", "'\\''")
    sources = [(archive_name_str, archive_bytes),
               *((f"{SLUG}-{sz}.png", body) for sz, body in icons.items())]
    pkgbuild = (
        f"# Maintainer: {maintainer}\n"
        f"pkgname='{SLUG}'\n"
        f"pkgver='{arch_pkgver}'\n"
        "pkgrel=1\n"
        f"pkgdesc='{linux['comment']}'\n"
        f"arch=('{arch_map.get(goarch, goarch)}')\n"
        f"license=('{licence}')\n"
        "depends=('gtk3' 'webkit2gtk-4.1')\n"
        "options=('!strip' '!debug')\n"
        f"source=({' '.join(repr(name) for name, _ in sources)})\n"
        f"sha256sums=({' '.join(repr(hashlib.sha256(body).hexdigest()) for _, body in sources)})\n\n"
        "package() {\n"
        '\tcd "$srcdir"\n'
        f'\tinstall -d "$pkgdir"/opt/{SLUG}\n'
        f'\tcp -dR -- bin licenses {LINUX_COMMAND} "$pkgdir"/opt/{SLUG}/\n'
        '\tinstall -d "$pkgdir"/usr/share/licenses\n'
        f'\tln -s ../../../opt/{SLUG}/licenses "$pkgdir"/usr/share/licenses/{SLUG}\n'
        f'\tfind "$pkgdir"/opt/{SLUG} -type d -exec chmod 755 {{}} +\n'
        '\tinstall -d "$pkgdir"/usr/bin\n'
        f'\tln -s ../../opt/{SLUG}/{LINUX_COMMAND} "$pkgdir"/usr/bin/{LINUX_COMMAND}\n'
        f"\tprintf '%s' '{quoted_entry}' |\n"
        f'\t\tinstall -Dm644 /dev/stdin "$pkgdir"/usr/share/applications/{APP_ID}.desktop\n'
        + "".join(
            f'\tinstall -Dm644 {SLUG}-{sz}.png "$pkgdir"/usr/share/icons/hicolor/{sz}/apps/{SLUG}.png\n'
            for sz in icons
        )
        + "}\n"
    )
    (out / "PKGBUILD").write_text(pkgbuild, encoding="utf-8")


# ---- Windows native shell (C11/Win32/WebView2) + PE resources + WiX v5 MSI ----

def make_ico_frames(png_path, sizes=(16, 32, 48, 256)):
    """Downscale an RGBA PNG into (size, png_bytes) frames for Windows ICO / RT_ICON resources."""
    frames = []
    with tempfile.TemporaryDirectory() as work:
        for sz in sizes:
            out = Path(work) / f"icon_{sz}.png"
            resize_rgba_png(png_path, out, sz)
            frames.append((sz, out.read_bytes()))
    return frames


def build_ico_bytes(frames):
    """Assemble a Windows PNG-in-ICO file from (size, png_bytes) frames."""
    out = bytearray(struct.pack("<HHH", 0, 1, len(frames)))
    offset = 6 + 16 * len(frames)
    for sz, png in frames:
        dim = 0 if sz >= 256 else sz
        out.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset))
        offset += len(png)
    for _, png in frames:
        out.extend(png)
    return bytes(out)


def _win_res_record(res_type, res_id, payload, lang=0x0409):
    """Single 32-bit Windows .RES resource record (4-byte aligned)."""
    rec = bytearray(struct.pack("<IIHHHHIHHII", len(payload), 32, 0xFFFF, res_type, 0xFFFF, res_id,
                                0, 0x0030, lang, 0, 0))
    rec.extend(payload)
    while len(rec) % 4:
        rec.append(0)
    return bytes(rec)


def windows_manifest_xml(app_id=APP_ID, description=APP_NAME):
    """Application manifest enabling ComCtl32 v6, asInvoker, Windows 10/11 compat, PerMonitorV2 DPI and long paths."""
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">\n'
        f'  <assemblyIdentity version="1.0.0.0" processorArchitecture="*" name="{app_id}" type="win32"/>\n'
        f'  <description>{description}</description>\n'
        '  <dependency>\n'
        '    <dependentAssembly>\n'
        '      <assemblyIdentity type="win32" name="Microsoft.Windows.Common-Controls" version="6.0.0.0"\n'
        '                        processorArchitecture="*" publicKeyToken="6595b64144ccf1df" language="*"/>\n'
        '    </dependentAssembly>\n'
        '  </dependency>\n'
        '  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">\n'
        '    <security>\n'
        '      <requestedPrivileges>\n'
        '        <requestedExecutionLevel level="asInvoker" uiAccess="false"/>\n'
        '      </requestedPrivileges>\n'
        '    </security>\n'
        '  </trustInfo>\n'
        '  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1">\n'
        '    <application>\n'
        '      <supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>\n'
        '    </application>\n'
        '  </compatibility>\n'
        '  <application xmlns="urn:schemas-microsoft-com:asm.v3">\n'
        '    <windowsSettings>\n'
        '      <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true/pm</dpiAware>\n'
        '      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>\n'
        '      <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>\n'
        '    </windowsSettings>\n'
        '  </application>\n'
        '</assembly>\n'
    )


def build_windows_app_res(version, frames, copyright_text="Copyright (c) 2026 Ynewtime", e2e=False):
    """Build a 32-bit Windows .RES file containing RT_VERSION, RT_ICON, RT_GROUP_ICON, and RT_MANIFEST."""
    res = bytearray(build_windows_version_res(
        version=version,
        file_description=APP_NAME,
        original_filename=f"{APP_NAME}.exe",
        product_name=APP_NAME,
        company_name="Ynewtime",
        legal_copyright=copyright_text,
    ))
    if frames:
        grp = bytearray(struct.pack("<HHH", 0, 1, len(frames)))
        for idx, (sz, png) in enumerate(frames, start=1):
            res.extend(_win_res_record(3, idx, png))
            dim = 0 if sz >= 256 else sz
            grp.extend(struct.pack("<BBBBHHIH", dim, dim, 0, 0, 1, 32, len(png), idx))
        res.extend(_win_res_record(14, 1, bytes(grp)))
    manifest = windows_manifest_xml(APP_ID + (E2E_IDENTIFIER if e2e else ""), APP_NAME)
    res.extend(_win_res_record(24, 1, manifest.encode("utf-8")))
    return bytes(res)


def license_to_rtf(text):
    """Convert plain-text LICENSE to pure-ASCII RTF for WiX WixUI_InstallDir license dialog.

    WiX imports License.rtf into the MSI string table for every culture (including
    ja-JP code page 932). Encoding non-ASCII code points with RTF ``\\uN?`` escapes
    keeps the output strictly 7-bit ASCII so every MSI code page accepts it while
    RichEdit still renders the original Unicode glyphs.
    """
    lines = []
    for line in text.splitlines():
        parts = []
        for ch in line.rstrip():
            code = ord(ch)
            if ch == "\\":
                parts.append("\\\\")
            elif ch == "{":
                parts.append("\\{")
            elif ch == "}":
                parts.append("\\}")
            elif ch == "\t":
                parts.append("\\tab ")
            elif 32 <= code < 127:
                parts.append(ch)
            elif code < 32 or code == 127:
                continue
            else:
                for (unit,) in struct.iter_unpack("<h", ch.encode("utf-16-le")):
                    parts.append(f"\\u{unit}?")
        lines.append("".join(parts) + "\\par")
    return "{\\rtf1\\ansi\\ansicpg1252\\uc1\\deff0{\\fonttbl{\\f0 Segoe UI;}}\\fs18 " + "\n".join(lines) + "\n}"


def generate_licenses_wxs(licenses_dir, out_wxs):
    """Generate a WiX v4/v5 fragment installing every attribution file under LicensesFolder with
    deterministic UUIDv5 component GUIDs, HKCU RegistryValue KeyPaths (ICE38) and RemoveFolder (ICE64)."""
    def safe_id(prefix, rel):
        return f"{prefix}_{hashlib.sha256(rel.encode('utf-8')).hexdigest()[:12]}"

    def det_guid(key):
        return str(uuid.uuid5(WIX_COMPONENT_NAMESPACE, key)).upper()

    def xml_escape(value):
        return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")

    comp_ids = []

    def walk_dir(directory, rel_prefix, indent):
        lines = []
        dirs = sorted(p for p in directory.iterdir() if p.is_dir())
        files = sorted(p for p in directory.iterdir() if p.is_file())
        dir_key = rel_prefix or "root"
        dir_comp_id = safe_id("LicDirComp", dir_key)
        comp_ids.append(dir_comp_id)
        lines.append(f'{indent}<Component Id="{dir_comp_id}" Guid="{det_guid("dir:" + dir_key)}">')
        lines.append(f'{indent}  <RegistryValue Root="HKCU" Key="Software\\Ynewtime\\Markitai\\Files" '
                     f'Name="{safe_id("dir", dir_key)}" Type="integer" Value="1" KeyPath="yes" />')
        rm_id = safe_id("RmDir", rel_prefix) if rel_prefix else "RmLicensesRoot"
        lines.append(f'{indent}  <RemoveFolder Id="{rm_id}" On="uninstall" />')
        lines.append(f'{indent}</Component>')
        for path in files:
            rel = f"{rel_prefix}/{path.name}" if rel_prefix else path.name
            comp_id = safe_id("LicComp", rel)
            comp_ids.append(comp_id)
            fid = safe_id("LicFile", rel)
            lines.append(f'{indent}<Component Id="{comp_id}" Guid="{det_guid("file:" + rel)}">')
            lines.append(f'{indent}  <File Id="{fid}" Source="{xml_escape(str(path))}" />')
            lines.append(f'{indent}  <RegistryValue Root="HKCU" Key="Software\\Ynewtime\\Markitai\\Files" '
                         f'Name="{safe_id("lic", rel)}" Type="integer" Value="1" KeyPath="yes" />')
            lines.append(f'{indent}</Component>')
        for sub in dirs:
            sub_rel = f"{rel_prefix}/{sub.name}" if rel_prefix else sub.name
            did = safe_id("LicDir", sub_rel)
            lines.append(f'{indent}<Directory Id="{did}" Name="{xml_escape(sub.name)}">')
            lines.extend(walk_dir(sub, sub_rel, indent + "  "))
            lines.append(f'{indent}</Directory>')
        return lines

    body = walk_dir(Path(licenses_dir), "", "      ")
    xml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Wix xmlns="http://wixtoolset.org/schemas/v4/wxs">',
        '  <Fragment>',
        '    <DirectoryRef Id="LicensesFolder">',
        *body,
        '    </DirectoryRef>',
        '    <ComponentGroup Id="LicensesGroup">',
        *[f'      <ComponentRef Id="{cid}" />' for cid in comp_ids],
        '    </ComponentGroup>',
        '  </Fragment>',
        '</Wix>',
    ]
    Path(out_wxs).write_text("\n".join(xml) + "\n", encoding="utf-8")


def find_vcvars64():
    """Return path to Visual Studio vcvars64.bat, or None when cl.exe is already on PATH."""
    if shutil.which("cl"):
        return None
    vswhere = (Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
               / "Microsoft Visual Studio" / "Installer" / "vswhere.exe")
    if vswhere.is_file():
        res = subprocess.run(
            [str(vswhere), "-latest", "-products", "*",
             "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
             "-property", "installationPath"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if lines:
            cand = Path(lines[0]) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if cand.is_file():
                return cand
    for base in (
        Path(r"C:\Program Files\Microsoft Visual Studio"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
    ):
        if base.is_dir():
            for cand in sorted(base.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"), reverse=True):
                if cand.is_file():
                    return cand
    raise SystemExit("MSVC cl.exe not on PATH and vcvars64.bat not found; install Visual Studio C++ Build Tools")


def msvc_environment():
    """Return an environment dict with MSVC x64 tools (cl, link, Windows SDK) on PATH/INCLUDE/LIB."""
    vcvars = find_vcvars64()
    if vcvars is None:
        return dict(os.environ)
    with tempfile.TemporaryDirectory() as work:
        bat = Path(work) / "vcvars_dump.bat"
        bat.write_text(f'@echo off\r\ncall "{vcvars}" >nul || exit /b %ERRORLEVEL%\r\nset\r\n', encoding="utf-8")
        res = subprocess.run(
            ["cmd.exe", "/d", "/c", str(bat)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
    if res.returncode != 0:
        raise SystemExit(f"vcvars64.bat failed ({res.returncode}): {res.stderr or res.stdout}")
    env = {}
    for line in res.stdout.splitlines():
        name, sep, value = line.partition("=")
        if sep and name:
            env[name] = value
    return env


def find_wix():
    """Locate the WiX v5 CLI executable (WIX_BIN env, PATH, or global dotnet tools)."""
    explicit = os.environ.get("WIX_BIN")
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("wix")
    if found:
        return found
    dotnet_wix = Path.home() / ".dotnet" / "tools" / "wix.exe"
    if dotnet_wix.is_file():
        return str(dotnet_wix)
    raise SystemExit("WiX Toolset v5 (`wix`) not found; install via "
                     "`dotnet tool install --global wix --version 5.0.2` and add "
                     "`WixToolset.UI.wixext` + `WixToolset.Util.wixext`")


def msvc_cl(env):
    """Resolve cl.exe inside `env`'s PATH (CreateProcess on Windows searches the parent PATH, not env)."""
    path_val = next((v for k, v in env.items() if k.lower() == "path"), None)
    return shutil.which("cl", path=path_val) or "cl"


def windows_cl_command(root, output, obj_dir, res_path=None, e2e=False, cl="cl"):
    """MSVC `cl` invocation compiling the native C11/Win32/WebView2 Windows Markitai binary."""
    native = root / APP_DIR
    sources = [native / rel for rel in NATIVE_CORE_SOURCES + NATIVE_WINDOWS_SOURCES]
    if e2e:
        sources += [native / rel for rel in NATIVE_WINDOWS_E2E_SOURCES]
    obj_prefix = str(obj_dir).rstrip("\\/") + "\\"
    cmd = [
        cl,
        "/nologo",
        "/std:c11",
        "/W4",
        "/WX",
        *(["/Od", "/DMARKITAI_E2E=1"] if e2e else ["/O2", "/GL"]),
        "/DUNICODE",
        "/D_UNICODE",
        "/DWIN32_LEAN_AND_MEAN",
        "/D_CRT_SECURE_NO_WARNINGS",
        f"/I{native / 'core'}",
        f"/I{native / 'windows'}",
        *[str(s) for s in sources],
        f"/Fe:{output}",
        f"/Fo:{obj_prefix}",
        "/link",
        "/SUBSYSTEM:WINDOWS",
        *([] if e2e else ["/LTCG", "/OPT:REF", "/OPT:ICF"]),
    ]
    if res_path is not None:
        cmd.append(str(res_path))
    cmd.extend(NATIVE_WINDOWS_APP_LIBS)
    return cmd


def embed_msi_transforms(base_msi, transforms, arch="x64"):
    """Generate localized .mst transforms against `base_msi`, embed them in `_Storages`,
    and update SummaryInformation Template so Windows Installer selects the UI language automatically."""
    msi = ctypes.WinDLL("msi")
    msidbopen_readonly = ctypes.c_wchar_p(0)
    msidbopen_transact = ctypes.c_wchar_p(1)

    h_base = ctypes.c_uint32()
    rc = msi.MsiOpenDatabaseW(str(base_msi), msidbopen_transact, ctypes.byref(h_base))
    if rc != 0:
        raise SystemExit(f"MsiOpenDatabaseW({base_msi}) failed: {rc}")
    try:
        lcids = ["1033"]
        for lcid, loc_msi, mst_path in transforms:
            h_loc = ctypes.c_uint32()
            rc = msi.MsiOpenDatabaseW(str(loc_msi), msidbopen_readonly, ctypes.byref(h_loc))
            if rc != 0:
                raise SystemExit(f"MsiOpenDatabaseW({lcid}) failed: {rc}")
            try:
                rc = msi.MsiDatabaseGenerateTransformW(h_loc, h_base, str(mst_path), 0, 0)
                if rc != 0:
                    raise SystemExit(f"MsiDatabaseGenerateTransformW({lcid}) failed: {rc}")
                rc = msi.MsiCreateTransformSummaryInfoW(h_loc, h_base, str(mst_path), 0, 0)
                if rc != 0:
                    raise SystemExit(f"MsiCreateTransformSummaryInfoW({lcid}) failed: {rc}")
            finally:
                msi.MsiCloseHandle(h_loc)

            h_view = ctypes.c_uint32()
            rc = msi.MsiDatabaseOpenViewW(h_base, "INSERT INTO `_Storages` (`Name`, `Data`) VALUES (?, ?)",
                                          ctypes.byref(h_view))
            if rc != 0:
                raise SystemExit(f"MsiDatabaseOpenViewW(_Storages) failed: {rc}")
            try:
                h_rec = msi.MsiCreateRecord(2)
                msi.MsiRecordSetStringW(h_rec, 1, str(lcid))
                rc = msi.MsiRecordSetStreamW(h_rec, 2, str(mst_path))
                if rc != 0:
                    raise SystemExit(f"MsiRecordSetStreamW({lcid}) failed: {rc}")
                rc = msi.MsiViewExecute(h_view, h_rec)
                msi.MsiCloseHandle(h_rec)
                if rc != 0:
                    raise SystemExit(f"MsiViewExecute({lcid}) failed: {rc}")
            finally:
                msi.MsiCloseHandle(h_view)
            lcids.append(str(lcid))

        h_sum = ctypes.c_uint32()
        rc = msi.MsiGetSummaryInformationW(h_base, None, 1, ctypes.byref(h_sum))
        if rc != 0:
            raise SystemExit(f"MsiGetSummaryInformationW failed: {rc}")
        try:
            vt_lpstr = 30
            tpl = f"{arch};" + ",".join(lcids)
            rc = msi.MsiSummaryInfoSetPropertyW(h_sum, 7, vt_lpstr, 0, None, tpl)
            if rc != 0:
                raise SystemExit(f"MsiSummaryInfoSetPropertyW(Template) failed: {rc}")
            rc = msi.MsiSummaryInfoPersist(h_sum)
            if rc != 0:
                raise SystemExit(f"MsiSummaryInfoPersist failed: {rc}")
        finally:
            msi.MsiCloseHandle(h_sum)

        rc = msi.MsiDatabaseCommit(h_base)
        if rc != 0:
            raise SystemExit(f"MsiDatabaseCommit failed: {rc}")
    finally:
        msi.MsiCloseHandle(h_base)


def build_windows_native(platform, version, e2e, root, out):
    """Compile the native C11/Win32/WebView2 Markitai.exe with PE resources and package the WiX v5 MSI."""
    app_dir = root / APP_DIR
    config = json.loads((app_dir / APP_CONFIG).read_text(encoding="utf-8"))
    goarch = platform.split("/")[1]
    wix_arch = {"amd64": "x64", "arm64": "arm64"}[goarch]
    msi_tpl_arch = {"amd64": "x64", "arm64": "Arm64"}[goarch]
    copyright_text = config.get("copyright", "Copyright (c) 2026 Ynewtime")

    out.mkdir(parents=True, exist_ok=True)
    staged_res = app_dir / "resources"
    staged_cli = staged_res / resources_dir(platform) / "bin" / program_name(platform)
    bin_dir = out / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    bundled_cli = bin_dir / program_name(platform)
    shutil.copyfile(staged_cli, bundled_cli)
    bundled_cli.chmod(0o755)

    staged_licenses = staged_res / "licenses" / "markitai"
    if staged_licenses.is_dir():
        shutil.copytree(staged_licenses, out / "licenses" / "markitai")
    else:
        (out / "licenses" / "markitai").mkdir(parents=True, exist_ok=True)

    icon_src = (app_dir / config["icon"]).resolve()
    frames = make_ico_frames(icon_src) if icon_src.is_file() else []
    env = msvc_environment()

    with tempfile.TemporaryDirectory() as work_str:
        work = Path(work_str)
        obj_dir = work / "obj"
        obj_dir.mkdir()
        ico_path = work / f"{APP_NAME}.ico"
        if frames:
            ico_path.write_bytes(build_ico_bytes(frames))
        res_path = work / f"{APP_NAME}.res"
        res_path.write_bytes(build_windows_app_res(version, frames, copyright_text=copyright_text, e2e=e2e))

        exe_path = out / f"{APP_NAME}.exe"
        run_cmd(windows_cl_command(root, exe_path, obj_dir, res_path=res_path, e2e=e2e, cl=msvc_cl(env)),
                cwd=root, environment=env)

        if e2e:
            return

        wix = find_wix()
        wix_dir = app_dir / "windows" / "wix"
        cab_cache = work / "cabcache"
        cab_cache.mkdir()
        license_src = root / "LICENSE"
        lic_rtf = work / "License.rtf"
        lic_rtf.write_text(license_to_rtf(license_src.read_text(encoding="utf-8")), encoding="ascii")
        lic_wxs = work / "licenses.wxs"
        generate_licenses_wxs(out / "licenses", lic_wxs)

        product_ver = msi_version(version)
        # Share one ProductCode across all localized culture builds so embedded
        # language transforms only localize UI text and never alter ProductCode.
        product_code = str(uuid.uuid5(uuid.NAMESPACE_URL, f"https://markitai.dev/msi/product/{version}/{wix_arch}")).upper()
        msis = {}
        for culture, _lcid in WIX_CULTURES:
            loc_msi = work / f"{SLUG}-{culture}.msi"
            run_cmd([
                wix, "build", "-arch", wix_arch,
                "-cc", str(cab_cache),
                "-ext", "WixToolset.UI.wixext",
                "-ext", "WixToolset.Util.wixext",
                "-culture", culture,
                "-loc", str(wix_dir / f"{culture}.wxl"),
                "-d", f"MsiVersion={product_ver}",
                "-d", f"ProductCode={product_code}",
                "-d", f"StageDir={out}",
                "-d", f"IconPath={ico_path}",
                "-d", f"LicenseRtf={lic_rtf}",
                str(wix_dir / "Markitai.wxs"),
                str(lic_wxs),
                "-o", str(loc_msi),
            ], cwd=root)
            msis[culture] = loc_msi

        final_msi = out / f"{SLUG}-{version}-{goarch}.msi"
        shutil.copyfile(msis["en-US"], final_msi)
        transforms = [
            (lcid, msis[culture], work / f"{culture}.mst")
            for culture, lcid in WIX_CULTURES if culture != "en-US"
        ]
        embed_msi_transforms(final_msi, transforms, arch=msi_tpl_arch)


def build(platform, e2e=False, *, root=ROOT, sign_identity=None):
    if platform not in SHIPPED:
        raise SystemExit(f"This round builds {', '.join(sorted(SHIPPED))}, not {platform}")
    version = app_version(root)
    resources = root / APP_DIR / "resources"
    stamp_path = resources / STAMP
    stamp = json.loads(stamp_path.read_text(encoding="utf-8")) if stamp_path.exists() else None
    if (stamp is None or
            (stamp.get("version"), stamp.get("platform"), stamp.get("handshake")) !=
            (version, platform, HANDSHAKE_PROTOCOL)):
        held = ("nothing staged" if stamp is None
                else f"{stamp.get('platform')} {stamp.get('version')} (handshake={stamp.get('handshake')})")
        raise SystemExit(
            f"{APP_DIR}/resources holds {held}, not {platform} {version} (handshake={HANDSHAKE_PROTOCOL}); "
            f"run: desktop_web_build.py stage --archive {archive_name(version, PLATFORMS[platform])}"
        )
    out = root / APP_DIR / ("build/e2e" if e2e else "build") / resources_dir(platform)
    if out.exists():
        shutil.rmtree(out)
    if platform.startswith("darwin/"):
        build_macos_native(platform, version, e2e, root, out, sign_identity=sign_identity)
    elif platform.startswith("linux/"):
        build_linux_native(platform, version, e2e, root, out)
    else:
        build_windows_native(platform, version, e2e, root, out)
    app, program, packages = layout(platform, version)
    if e2e:
        for name in packages:
            (out / name).unlink(missing_ok=True)
    names = sorted(path.name for path in out.iterdir())
    check_artifacts(names)
    if app not in names or packages & set(names) != (set() if e2e else packages):
        raise SystemExit(f"{out} has {names}; expected {app} and {'none' if e2e else 'all'} of {sorted(packages)}")
    bundled = out / program
    if not os.access(bundled, os.X_OK):
        raise SystemExit(f"{bundled} is missing or not executable")
    for name in names:
        print(out / name)
    return out


def vet_native(root=ROOT):
    """Validate metadata & WiX XML, run desktop/native/core unit tests, and compile-check host shells."""
    native = root / APP_DIR
    version = app_version(root)
    msi_version(version)
    wix_dir = native / "windows" / "wix"
    if wix_dir.is_dir():
        for xml_path in sorted(wix_dir.glob("*.wx[sl]")):
            if xml_path.name.startswith("."):
                continue
            try:
                ET.parse(xml_path)
            except ET.ParseError as error:
                raise SystemExit(f"{xml_path.relative_to(root)}: invalid XML: {error}") from None

    if not (native / "core/mw_test.c").is_file():
        return
    native_host = host_platform()
    core_sources = [str(native / rel) for rel in NATIVE_CORE_SOURCES]
    with tempfile.TemporaryDirectory() as work_str:
        work = Path(work_str)
        if native_host.startswith(("darwin/", "linux/")):
            cc = "clang" if native_host.startswith("darwin/") else (shutil.which("cc") or shutil.which("gcc") or "clang")
            test_bin = work / "mw_test"
            run_cmd([cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
                     f"-I{native / 'core'}", *core_sources, str(native / "core/mw_test.c"),
                     "-lpthread", "-lm", "-o", str(test_bin)], cwd=root)
            run_cmd([str(test_bin)], cwd=root)
            if native_host.startswith("darwin/"):
                run_cmd(macos_clang_command(root, native_host, work / "mw-release", e2e=False), cwd=root)
                run_cmd(macos_clang_command(root, native_host, work / "mw-e2e", e2e=True), cwd=root)
                if (native / "macos/mw_macos_cookies_test.m").is_file():
                    ck_test = work / "mw_macos_cookies_test"
                    run_cmd([
                        "clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror", "-O2",
                        f"-I{native / 'core'}", f"-I{native / 'macos'}",
                        str(native / "macos/mw_macos_cookies.m"),
                        str(native / "macos/mw_macos_cookies_test.m"),
                        "-framework", "Cocoa", "-framework", "WebKit", "-framework", "Security",
                        "-lsqlite3", "-o", str(ck_test),
                    ], cwd=root)
                    run_cmd([str(ck_test)], cwd=root)
            else:
                run_cmd(linux_cc_command(root, work / "mw-release", e2e=False, cc=cc), cwd=root)
                run_cmd(linux_cc_command(root, work / "mw-e2e", e2e=True, cc=cc), cwd=root)
        elif native_host.startswith("windows/"):
            env = msvc_environment()
            cl_exe = msvc_cl(env)
            test_obj = work / "test_obj"
            test_obj.mkdir()
            test_exe = work / "mw_test.exe"
            run_cmd([
                cl_exe, "/nologo", "/std:c11", "/W4", "/WX", "/O2",
                "/DUNICODE", "/D_UNICODE", "/DWIN32_LEAN_AND_MEAN", "/D_CRT_SECURE_NO_WARNINGS",
                f"/I{native / 'core'}", *core_sources, str(native / "core/mw_test.c"),
                f"/Fe:{test_exe}", f"/Fo:{str(test_obj).rstrip(chr(92))}\\",
                "/link", "/SUBSYSTEM:CONSOLE", *NATIVE_WINDOWS_CORE_LIBS,
            ], cwd=root, environment=env)
            run_cmd([str(test_exe)], cwd=root, environment=env)
            res_path = work / "vet.res"
            res_path.write_bytes(build_windows_app_res(version, []))
            for label, is_e2e in (("rel", False), ("e2e", True)):
                obj = work / f"obj_{label}"
                obj.mkdir()
                run_cmd(windows_cl_command(root, work / f"mw-{label}.exe", obj, res_path=res_path, e2e=is_e2e, cl=cl_exe),
                        cwd=root, environment=env)


def vet(root=ROOT):
    vet_native(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage",
                                  help=f"put a release archive's markitai and attribution notices in {APP_DIR}/resources")
    staging.add_argument("--archive", type=Path, required=True)
    staging.add_argument("--sums", type=Path, help="the release's SHA256SUMS")
    building = commands.add_parser("build", help="build the app from the staged resources")
    building.add_argument("--platform", required=True, choices=sorted(SHIPPED))
    building.add_argument("--e2e", action="store_true", help="the automation build scripts/desktop_web_e2e.py drives")
    building.add_argument("--sign-identity",
                          help="macOS codesign identity (overrides MARKITAI_MACOS_SIGN_IDENTITY; defaults to ad-hoc '-')")
    commands.add_parser("vet", help="validate metadata/WiX XML, run core C tests and compile-check host shells")
    commands.add_parser("archive-key", help="name what a CLI archive of HEAD is built from")
    args = parser.parse_args(argv)
    if args.command == "stage":
        stage(args.archive.resolve(), args.sums.resolve() if args.sums else None)
    elif args.command == "build":
        build(args.platform, args.e2e, sign_identity=args.sign_identity)
    elif args.command == "archive-key":
        print(archive_key())
    else:
        vet()
    return 0


if __name__ == "__main__":
    sys.exit(main())
