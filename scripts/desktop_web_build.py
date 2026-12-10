#!/usr/bin/env python3
"""Build Markitai desktop app (desktop/web/, desktop/native/) around a released markitai CLI.

  stage --archive PATH [--sums SHA256SUMS]
        Replace the Git-ignored desktop/web/resources/ with the archive's
        markitai, at <goos>-<goarch>/bin/, and the app's licences: the
        archive's attribution under licenses/markitai/, Go's and every linked
        module's under licenses/go/. With --sums the archive's SHA-256 must
        be the one SHA256SUMS lists.
  build --platform darwin/arm64|linux/amd64|windows/amd64 [--e2e]
        Build the staged app in desktop/web/build/<goos>-<goarch>/:
        Markitai.app and markitai-<version>-arm64.dmg for macOS; the
        markitai-desktop executable with bin/ and licenses/ beside it,
        markitai_<version>_amd64.deb,
        markitai-<version>-linux-amd64.tar.gz with install.sh, and a
        PKGBUILD for Linux, each installing the desktop entry as
        dev.markitai.app.desktop and linking markitai-desktop in PATH (so it
        never shadows the CLI markitai binary); Markitai.exe with bin/ and
        licenses/ beside it and the installer
        markitai-setup-<version>-amd64.exe for Windows. --e2e makes the
        debug/e2e build with the automation socket, without the disk image,
        the installer or the Linux packages, in desktop/web/build/e2e/, for
        scripts/desktop_web_e2e.py: with its own identifier (".e2e" added),
        so it keeps no web view data where an installed Markitai does.
  vet   C11/ObjC native tests and compile checks plus gofmt, go vet and go
        test of desktop/web/ for darwin, linux and windows; tests run on this
        system and compile for the others.
  archive-key
        Sixteen hex digits naming what a CLI archive of HEAD is built from
        (ARCHIVE_SOURCES): the workflow's cache keeps an archive under them,
        so a commit that changes none of those files builds no new one.

The input is a release-shaped CLI archive (`release_build.py cli`, or the
GitHub release's); nothing here downloads. The app's version is the
workspace's: `release_build.py prepare-version` writes desktop/web/mygo.json,
and stage refuses an archive when Cargo.toml, mygo.json and the archive name
disagree. No artifact may be named like a CLI archive (markitai-cli-v...),
which the CLI's updater and setup scripts match.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import lzma
import os
import platform as host
import plistlib
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
import tomllib
import zlib

from cli_documentation import DOCUMENTATION_PATHS
from package_cli_target import workspace_version
from release_build import TARGETS, archive_attribution, archive_name, extract_release_archive

ROOT = Path(__file__).resolve().parents[1]
# What `release_build.py cli` makes an archive from: the Rust workspace with the crates it vendors and
# the files outside it that it compiles in or its tests read, the attribution and the guides the
# archive carries, and the scripts that build it. A directory ends in "/".
ARCHIVE_SOURCES = (".gitattributes", "Cargo.lock", "Cargo.toml", "LICENSE", "NOTICE", "crates/", "docs/schema/",
                   "licenses/", "scripts/", "tests/", "vendor/", *DOCUMENTATION_PATHS)
# Scripts no archive is built with: the scripts' tests, the app's own, and the setup scripts the website serves.
NOT_ARCHIVE_SOURCES = re.compile(r"scripts/(test_[^/]*\.py|desktop_web_[^/]*\.py|install/.*)")
# The app's Go module and mygo project (Linux & Windows), and native C/ObjC shell (macOS).
APP_DIR = "desktop/web"
NATIVE_DIR = "desktop/native"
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
    "macos/main_macos.m",
)
NATIVE_MACOS_E2E_SOURCES = (
    "macos/mw_macos_e2e.m",
)
NATIVE_MACOS_FRAMEWORKS = ("Cocoa", "WebKit", "CoreFoundation", "UniformTypeIdentifiers")
NATIVE_LINUX_SOURCES = (
    "linux/mw_gtk_dyn.c",
    "linux/mw_linux_app.c",
    "linux/main_linux.c",
)
NATIVE_LINUX_E2E_SOURCES = (
    "linux/mw_linux_e2e.c",
)
# mygo platform -> release target; the platform, "/" made "-", names mygo's
# resource directory (resources/darwin-arm64).
PLATFORMS = {
    "darwin/arm64": "aarch64-apple-darwin",
    "darwin/amd64": "x86_64-apple-darwin",
    "linux/amd64": "x86_64-unknown-linux-gnu",
    "linux/arm64": "aarch64-unknown-linux-gnu",
    "windows/amd64": "x86_64-pc-windows-msvc",
    "windows/arm64": "aarch64-pc-windows-msvc",
}
# Built and verified this round; the others stage and compile only.
SHIPPED = {"darwin/arm64", "linux/amd64", "windows/amd64"}
CLI_ASSET_PREFIX = "markitai-cli-v"
# Licence files at a Go module's root.
LICENCE_PREFIXES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "PATENTS")
# What stage records beside the resources; hidden, so mygo does not ship it.
STAMP = ".stage.json"
# The e2e build's mygo project, within APP_DIR, and what it adds to the app's identifier.
E2E_PROJECT = "build/e2e-project"
E2E_IDENTIFIER = ".e2e"
# APP_DIR/mygo.json's name, slug (which names the artifacts), Linux command (distinct from CLI
# `markitai` so PATH symlinks never shadow it), and identifier (window class & desktop entry ID).
APP_NAME = "Markitai"
SLUG = "markitai"
LINUX_COMMAND = "markitai-desktop"
APP_ID = "dev.markitai.app"
# The Linux entry's keys mygo build writes none of; Comment and Categories are APP_DIR/mygo.json's.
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
    """(Cargo workspace version, desktop/web/mygo.json version)."""
    cargo = workspace_version((root / "Cargo.toml").read_text(encoding="utf-8"))
    app = json.loads((root / APP_DIR / "mygo.json").read_text(encoding="utf-8"))["version"]
    return cargo, app


def app_version(root):
    cargo, app = versions(root)
    if cargo != app:
        raise SystemExit(f"{APP_DIR}/mygo.json says {app}, Cargo.toml {cargo}; "
                         f"run release_build.py prepare-version or fix {APP_DIR}/mygo.json")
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
            result = subprocess.run([str(program), "--version"], capture_output=True, text=True, timeout=60,
                                    env=environment, cwd=work)
        except subprocess.TimeoutExpired:
            raise SystemExit(f"{program} --version did not answer within 60 s") from None
    printed = result.stdout.strip()
    if printed != f"markitai {version}":
        stderr = result.stderr.strip()[-2000:]
        raise SystemExit(f"{program} --version printed {printed!r} and exited {result.returncode}, "
                         f"not 'markitai {version}'" + (f"\n{stderr}" if stderr else ""))


def go(arguments, cwd, environment=None, capture=False):
    command = ["go", *arguments]
    print("+ " + " ".join(command), flush=True)
    result = subprocess.run(command, cwd=cwd, env=environment, check=False, text=True,
                            stdout=subprocess.PIPE if capture else None)
    if result.returncode:
        raise SystemExit(f"{' '.join(command)} exited {result.returncode}")
    return result.stdout


def go_environment(platform, **extra):
    goos, goarch = platform.split("/")
    return dict(os.environ, GOOS=goos, GOARCH=goarch, CGO_ENABLED="0", **extra)


def go_modules(root, platform):
    """(path, version, directory) of every module linked into the app for `platform`."""
    listed = go(["list", "-deps", "-f",
                 "{{with .Module}}{{if not .Main}}{{.Path}}\t{{.Version}}\t{{.Dir}}{{end}}{{end}}", "."],
                cwd=root / APP_DIR, environment=go_environment(platform), capture=True)
    return sorted({tuple(line.split("\t")) for line in listed.splitlines() if line})


def go_root():
    return Path(go(["env", "GOROOT"], cwd=ROOT, capture=True).strip())


def licence_files(directory):
    return sorted(path for path in Path(directory).iterdir()
                  if path.is_file() and path.name.upper().startswith(LICENCE_PREFIXES))


def stage_go_licences(destination, modules, goroot):
    """Go's licence and each module's, with a README listing them; a module without one fails."""
    rows = []
    for owner, version, directory in [("Go", "", goroot), *modules]:
        if not str(directory):
            raise SystemExit(f"{owner} {version}: go list gave no module directory; run go mod download")
        found = licence_files(directory)
        if not found:
            raise SystemExit(f"{owner} {version}: no licence file in {directory}")
        target = destination / ("go" if owner == "Go" else owner)
        target.mkdir(parents=True, exist_ok=True)
        for path in found:
            shutil.copyfile(path, target / path.name)
        where = target.relative_to(destination).as_posix()
        rows.append(f"- {owner} {version}".rstrip() + ": " + ", ".join(f"{where}/{path.name}" for path in found))
    (destination / "README.md").write_text(
        "# Go licences\n\nThe Markitai desktop app is a Go program. It links the Go standard library and "
        "these modules:\n\n" + "\n".join(rows) + "\n", encoding="utf-8")


def stage(archive, sums=None, *, root=ROOT, modules=None, goroot=None, host_system=None):
    """Replace desktop/web/resources with the archive's program and the app's licences. The new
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
        for relative, data in archive_attribution(archive).items():
            path = staged / "licenses/markitai" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if not platform.startswith(("darwin/", "linux/")):
            stage_go_licences(staged / "licenses/go",
                              go_modules(root, platform) if modules is None else modules,
                              go_root() if goroot is None else goroot)
        stamp = {"version": version, "platform": platform, "archive": archive.name,
                 "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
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


def mygo_build_command(platform, e2e, goflags=""):
    """`go tool mygo build` arguments, run in APP_DIR, and the extra environment; the e2e build of
    E2E_PROJECT keeps the inspector the automation plugin needs, makes no disk image or installer
    (mygo build has no flag to skip the Linux packages, which build deletes), goes to build/e2e and
    adds its tag to `goflags`: mygo build takes tags from GOFLAGS only."""
    arguments = ["tool", "mygo", "build", "-platform", platform]
    if e2e:
        return (arguments + ["-debug", "-skip-dmg", "-skip-installer", "-o", "../e2e", E2E_PROJECT],
                {"GOFLAGS": f"{goflags} -tags=e2e".strip()})
    return arguments, {}


def e2e_project(root=ROOT):
    """Write E2E_PROJECT: APP_DIR's mygo.json under the identifier plus E2E_IDENTIFIER, building the
    APP_DIR package with its resources. WKWebView keeps website data (localStorage, caches) by the
    bundle identifier outside HOME, so the e2e build must not share an installed app's."""
    app = root / APP_DIR
    project = app / E2E_PROJECT
    if project.exists():
        shutil.rmtree(project)
    project.mkdir(parents=True)
    config = json.loads((app / "mygo.json").read_text(encoding="utf-8"))
    back = os.path.relpath(app, project)
    config.update(identifier=config["identifier"] + E2E_IDENTIFIER, main=back,
                  icon=os.path.join(back, config["icon"]))
    (project / "mygo.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    try:
        (project / "resources").symlink_to(os.path.join(back, "resources"), target_is_directory=True)
    except OSError as error:
        # Without Developer Mode or the symlink privilege, a junction, which mygo reads the same.
        if os.name != "nt" or error.winerror != 1314:
            raise
        subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(project / "resources"), str(app / "resources")],
                       check=True, stdout=subprocess.DEVNULL)
    return project


def deb_version(version):
    """mygo's Debian version of `version`: a pre-release sorts before its release with "~"."""
    release, dash, pre = version.removeprefix("v").partition("-")
    return (release + ("~" + pre.replace("-", ".") if dash else "")).replace("+", "~")


def layout(platform, version):
    """What `mygo build` writes to APP_DIR/build/<goos>-<goarch>/ for `platform`: the app as it runs,
    its markitai relative to that directory, and the packages, with the files they are made from,
    that only a release build keeps. On Linux mygo build makes them with the e2e build too, and build
    deletes them there; the app's icon and desktop entry beside it are the app's, as install.sh
    installs it."""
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
        return f"{APP_NAME}.exe", f"bin/{program}", {f"{SLUG}-setup-{version}-{goarch}.exe"}
    raise SystemExit(f"No app layout for {platform}")


def desktop_entry(text):
    """text, a desktop entry as mygo build writes it, with ENTRY_KEYS and the window's class."""
    lines = text.rstrip("\n").split("\n")
    for key in (*ENTRY_KEYS, "StartupWMClass"):
        if any(line.startswith(key + "=") for line in lines):
            raise SystemExit(f"mygo build now writes {key} in the desktop entry: drop it from desktop_web_build.py")
    comments = [index for index, line in enumerate(lines) if line.startswith("Comment=")]
    if len(comments) != 1:
        raise SystemExit(f"the desktop entry has {len(comments)} Comment lines, not one: "
                         f"set linux.comment in {APP_DIR}/mygo.json")
    lines.insert(comments[0] + 1, "Comment[zh_CN]=" + ENTRY_KEYS["Comment[zh_CN]"])
    lines += [f"Keywords={ENTRY_KEYS['Keywords']}", f"StartupNotify={ENTRY_KEYS['StartupNotify']}",
              f"StartupWMClass={APP_ID}"]
    return "\n".join(lines) + "\n"


def replace_once(text, old, new, where):
    if text.count(old) != 1:
        raise SystemExit(f"{where}: expected {old!r} once, as mygo build writes it")
    return text.replace(old, new)


def rewrite_tar(data, changes, where, compression="gz"):
    """data, a .tar.gz, with each regular file `changes` names as its change(body) -> (name, body)
    makes it, and the other members as they were, written as a GNU tar: dpkg reads a name past 100
    characters, as the attribution's are, from that format's long-name member, and refuses the
    extended header a pax archive keeps one in ("unsupported PAX tar header type 'x'"). GNU tar,
    bsdtar (makepkg) and Go's archive/tar (mygo's updater) read both. Each named file must be
    there. `compression` is "gz" (level 9) or "xz" (preset 6, used for Debian's data.tar.xz)."""
    out, seen = io.BytesIO(), set()
    writer_args = {"compresslevel": 9} if compression == "gz" else {"preset": 6}
    with (tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as source,
          tarfile.open(fileobj=out, mode=f"w:{compression}", format=tarfile.GNU_FORMAT, **writer_args) as target):
        for member in source.getmembers():
            body = source.extractfile(member).read() if member.isfile() else None
            if member.isfile() and member.name in changes:
                seen.add(member.name)
                member.name, body = changes[member.name](body)
                member.size = len(body)
            target.addfile(member, None if body is None else io.BytesIO(body))
    if seen != changes.keys():
        raise SystemExit(f"{where}: no {', '.join(sorted(changes.keys() - seen))}, as mygo build writes it")
    return out.getvalue()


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


def finish_linux(out, version, root=ROOT):
    """mygo build's Linux packages in `out`, finished. The app runs as APP_ID (toolkit_linux.go),
    but mygo build names the desktop entry after the slug, which cannot hold a dot, and writes no
    Comment[zh_CN], Keywords, StartupNotify or StartupWMClass (linuxDesktopEntry, cmd/mygo/build.go).
    Every copy of the entry gets those keys: beside the app and in the .tar.gz, where install.sh and
    mygo's updater read it by the slug's name, and where install.sh, the Debian package and the
    PKGBUILD install it, as APP_ID.desktop. Each tar it writes again is a GNU tar (rewrite_tar). The
    Debian package gets the app's long description, the PKGBUILD the workspace's licence, which mygo build reads from
    a package.json the app does not have, with the app's licences in /usr/share/licenses/SLUG, and
    install.sh --uninstall removes the MIME cache it leaves with no type in it. It fails rather than
    guess when mygo build writes any of them differently, and writes nothing until all of them hold."""
    with open(root / "Cargo.toml", "rb") as file:
        licence = tomllib.load(file)["workspace"]["package"]["license"]
    goarch = out.name.removeprefix("linux-")
    template = f"{SLUG}.desktop"
    installed = f"usr/share/applications/{SLUG}.desktop"
    renamed = f"usr/share/applications/{APP_ID}.desktop"

    def entry(body):
        return desktop_entry(body.decode("utf-8")).encode("utf-8")

    written = {out / template: entry((out / template).read_bytes())}
    archive = out / f"{SLUG}-{version}-linux-{goarch}.tar.gz"
    before = archive.read_bytes()
    written[archive] = rewrite_tar(before, {template: lambda body: (template, entry(body))}, archive.name)

    script = out / "install.sh"
    text = replace_once(script.read_bytes().decode("utf-8"), 'desktop_file="$data_home/applications/$name.desktop"',
                        f'desktop_file="$data_home/applications/{APP_ID}.desktop"', script.name)
    written[script] = replace_once(text, '\tupdate_databases\n\techo "Uninstalled $app_name.', (
        '\tupdate_databases\n'
        "\t# update-desktop-database, as install.sh ran it, made the cache; with no entry left that\n"
        "\t# lists a type, it holds only its header.\n"
        '\tcache="$data_home/applications/mimeinfo.cache"\n'
        "\tif [ -f \"$cache\" ] && [ \"$(cat \"$cache\")\" = '[MIME Cache]' ]; then\n"
        '\t\trm -f "$cache"\n'
        "\tfi\n"
        '\techo "Uninstalled $app_name.'), script.name).encode("utf-8")

    pkgbuild = out / "PKGBUILD"
    text = replace_once(pkgbuild.read_bytes().decode("utf-8"), "license=('LicenseRef-custom')",
                        f"license=('{licence}')", pkgbuild.name)
    copy = f'\tcp -dR -- bin licenses {LINUX_COMMAND} "$pkgdir"/opt/{SLUG}/\n'
    text = replace_once(text, copy, copy + '\tinstall -d "$pkgdir"/usr/share/licenses\n'
                        f'\tln -s ../../../opt/{SLUG}/licenses "$pkgdir"/usr/share/licenses/{SLUG}\n', pkgbuild.name)
    inline = re.search(r"printf '%s' '(\[Desktop Entry\]\n.*?)' \|", text, re.S)
    if not inline:
        raise SystemExit(f"{pkgbuild.name}: no desktop entry as mygo build writes it")
    quoted = desktop_entry(inline.group(1)).replace("'", "'\\''")
    text = replace_once(text[:inline.start(1)] + quoted + text[inline.end(1):], f'"$pkgdir"/{installed}',
                        f'"$pkgdir"/{renamed}', pkgbuild.name)
    written[pkgbuild] = replace_once(text, hashlib.sha256(before).hexdigest(),
                                     hashlib.sha256(written[archive]).hexdigest(), pkgbuild.name).encode("utf-8")

    deb = out / f"{SLUG}_{deb_version(version)}_{goarch}.deb"
    members = read_ar(deb.read_bytes(), deb.name)
    if [header[:16].decode().strip() for header, _ in members] != ["debian-binary", "control.tar.gz", "data.tar.gz"]:
        raise SystemExit(f"{deb.name}: not the members mygo build writes")
    # A Debian package's members are GNU tars, as dpkg-deb writes them (rewrite_tar).
    # Recompress data.tar.gz as data.tar.xz (LZMA2, supported by every dpkg since Debian 6)
    # to cut the Linux .deb package size by ~30% (~9.5 MiB).
    data = rewrite_tar(members[2][1], {"./" + installed: lambda body: ("./" + renamed, entry(body))},
                       deb.name, compression="xz")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:xz") as files:
        digest = hashlib.md5(files.extractfile("./" + renamed).read()).hexdigest()

    def in_control(body):
        text = body.decode("utf-8")
        if not re.search(r"^Maintainer: [^<>\n]+ <[^<>@\s]+@[^<>\s]+>$", text, re.M):
            raise SystemExit(f"{deb.name}: its Maintainer is not 'Name <email>': set linux.maintainer of "
                             f"{APP_DIR}/mygo.json")
        description = "".join(f" {line}\n" for line in textwrap.wrap(DEB_DESCRIPTION, 76))
        text = replace_once(text, f" {APP_NAME} is a desktop application.\n", description, f"{deb.name} control")
        depends = re.findall(r"^Depends: .*\n", text, re.M)
        if len(depends) != 1 or re.search(r"^Recommends:", text, re.M):
            raise SystemExit(f"{deb.name}: its control has not one Depends and no Recommends, as mygo build "
                             "writes it")
        return "./control", text.replace(depends[0], depends[0] + f"Recommends: {DEB_RECOMMENDS}\n").encode("utf-8")

    def in_md5sums(body):
        text, found = re.subn(rf"^[0-9a-f]{{32}}  {re.escape(installed)}$", f"{digest}  {renamed}",
                              body.decode("utf-8"), flags=re.M)
        if found != 1:
            raise SystemExit(f"{deb.name}: md5sums names {installed} {found} times")
        return "./md5sums", text.encode("utf-8")

    control = rewrite_tar(members[1][1], {"./control": in_control, "./md5sums": in_md5sums}, deb.name)
    data_header = b"data.tar.xz".ljust(16) + members[2][0][16:]
    written[deb] = write_ar([members[0], (members[1][0], control), (data_header, data)])
    for path, body in written.items():
        path.write_bytes(body)


def run_cmd(command, cwd=None, environment=None):
    print("+ " + " ".join(str(part) for part in command), flush=True)
    result = subprocess.run([str(part) for part in command], cwd=cwd, env=environment, check=False, text=True)
    if result.returncode:
        raise SystemExit(f"{' '.join(str(part) for part in command)} exited {result.returncode}")


def macos_clang_command(root, platform, output, e2e=False, min_version="13.0"):
    """`clang` invocation compiling the native macOS C99/ObjC Markitai binary."""
    _, goarch = platform.split("/")
    clang_arch = {"arm64": "arm64", "amd64": "x86_64"}[goarch]
    native = root / NATIVE_DIR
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
    """Build Contents/Info.plist dict matching mygo.json metadata."""
    name = config["name"]
    identifier = config["identifier"] + (E2E_IDENTIFIER if e2e else "")
    macos = config.get("macos", {})
    min_ver = macos.get("minimumSystemVersion", "13.0")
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
        res = subprocess.run([str(p) for p in cmd], capture_output=True, text=True)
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


def build_macos_native(platform, version, e2e, root, out):
    """Compile and package the native macOS C/ObjC Markitai.app (and ULMO .dmg when not e2e)."""
    app_dir = root / APP_DIR
    config = json.loads((app_dir / "mygo.json").read_text(encoding="utf-8"))
    app_name = config["name"]
    min_ver = config.get("macos", {}).get("minimumSystemVersion", "13.0")
    goarch = platform.split("/")[1]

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
    run_cmd(["codesign", "--force", "--sign", "-", str(bundled_cli)])

    staged_licenses = staged_res / "licenses" / "markitai"
    if staged_licenses.is_dir():
        shutil.copytree(staged_licenses, res_dir / "licenses" / "markitai")

    run_cmd(["codesign", "--force", "--deep", "--sign", "-", str(bundle)])

    if not e2e:
        dmg_path = out / f"{SLUG}-{version}-{goarch}.dmg"
        make_macos_dmg(bundle, dmg_path, app_name)


def linux_cc_command(root, output, e2e=False, cc=None):
    """C11 compiler invocation for the native dlopen GTK3/WebKitGTK Linux Markitai binary."""
    compiler = cc or shutil.which("cc") or shutil.which("gcc") or "clang"
    native = root / NATIVE_DIR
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
        '\tarchive="$script_dir/$archive_name"\n'
        '\t[ -f "$archive" ] || fail "archive not found: $archive"\n'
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
        '\t[ -d "$app_dir" ] || fail "$app_name is not installed in $app_dir"\n'
        '\tif [ -L "$bin_dir/$cmd_name" ]; then\n'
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
    config = json.loads((app_dir / "mygo.json").read_text(encoding="utf-8"))
    linux = config["linux"]
    maintainer = linux.get("maintainer", "")
    if not re.fullmatch(r"[^<>\n]+ <[^<>@\s]+@[^<>\s]+>", maintainer):
        raise SystemExit(f"linux.maintainer is not 'Name <email>': set linux.maintainer of {APP_DIR}/mygo.json")
    with open(root / "Cargo.toml", "rb") as file:
        licence = tomllib.load(file)["workspace"]["package"]["license"]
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

    # Write PKGBUILD
    quoted_entry = installed_entry_bytes.decode("utf-8").replace("'", "'\\''")
    sources = [(archive_name_str, archive_bytes),
               *((f"{SLUG}-{sz}.png", body) for sz, body in icons.items())]
    pkgbuild = (
        f"# Maintainer: {maintainer}\n"
        f"pkgname='{SLUG}'\n"
        f"pkgver='{version}'\n"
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


def build(platform, e2e=False, *, root=ROOT):
    if platform not in SHIPPED:
        raise SystemExit(f"This round builds {', '.join(sorted(SHIPPED))}, not {platform}")
    version = app_version(root)
    resources = root / APP_DIR / "resources"
    stamp_path = resources / STAMP
    stamp = json.loads(stamp_path.read_text(encoding="utf-8")) if stamp_path.exists() else None
    if stamp is None or (stamp.get("version"), stamp.get("platform")) != (version, platform):
        held = "nothing staged" if stamp is None else f"{stamp.get('platform')} {stamp.get('version')}"
        raise SystemExit(f"{APP_DIR}/resources holds {held}, not {platform} {version}; run: desktop_web_build.py "
                         f"stage --archive {archive_name(version, PLATFORMS[platform])}")
    out = root / APP_DIR / ("build/e2e" if e2e else "build") / resources_dir(platform)
    if out.exists():
        shutil.rmtree(out)
    if platform.startswith("darwin/"):
        build_macos_native(platform, version, e2e, root, out)
    elif platform.startswith("linux/"):
        build_linux_native(platform, version, e2e, root, out)
    else:
        arguments, extra = mygo_build_command(platform, e2e, os.environ.get("GOFLAGS", ""))
        if e2e:
            e2e_project(root)
        go(arguments, cwd=root / APP_DIR, environment=dict(os.environ, **extra))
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
    """Compile and run desktop/native/core unit tests and native host shell compile checks."""
    native = root / NATIVE_DIR
    if not (native / "core/mw_test.c").is_file():
        return
    native_host = host_platform()
    if not (native_host.startswith("darwin/") or native_host.startswith("linux/")):
        return
    cc = "clang" if native_host.startswith("darwin/") else (shutil.which("cc") or shutil.which("gcc") or "clang")
    core_sources = [str(native / rel) for rel in NATIVE_CORE_SOURCES]
    with tempfile.TemporaryDirectory() as work:
        test_bin = Path(work) / "mw_test"
        run_cmd([cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
                 f"-I{native / 'core'}", *core_sources, str(native / "core/mw_test.c"),
                 "-lpthread", "-lm", "-o", str(test_bin)], cwd=root)
        run_cmd([str(test_bin)], cwd=root)
        if native_host.startswith("darwin/"):
            run_cmd(macos_clang_command(root, native_host, Path(work) / "mw-release", e2e=False), cwd=root)
            run_cmd(macos_clang_command(root, native_host, Path(work) / "mw-e2e", e2e=True), cwd=root)
        elif native_host.startswith("linux/"):
            run_cmd(linux_cc_command(root, Path(work) / "mw-release", e2e=False, cc=cc), cwd=root)
            run_cmd(linux_cc_command(root, Path(work) / "mw-e2e", e2e=True, cc=cc), cwd=root)


def vet(root=ROOT):
    vet_native(root)
    app = root / APP_DIR
    gofmt = go_root() / "bin" / ("gofmt.exe" if os.name == "nt" else "gofmt")
    unformatted = subprocess.run([str(gofmt), "-l", "."], cwd=app, capture_output=True, text=True,
                                 check=True).stdout.split()
    if unformatted:
        raise SystemExit("gofmt would change: " + ", ".join(unformatted))
    native = host_platform()
    for system in ["darwin", "linux", "windows"]:
        platform = native if native.startswith(system + "/") else f"{system}/amd64"
        environment = go_environment(platform)
        go(["vet", "./..."], cwd=app, environment=environment)
        if platform == native:
            go(["vet", "-tags", "e2e", "./..."], cwd=app, environment=environment)
            go(["test", "-count=1", "./..."], cwd=app, environment=environment)
        else:
            with tempfile.TemporaryDirectory() as work:
                go(["test", "-c", "-o", str(Path(work) / "web.test"), "."], cwd=app,
                   environment=environment)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage",
                                  help=f"put a release archive's markitai and the licences in {APP_DIR}/resources")
    staging.add_argument("--archive", type=Path, required=True)
    staging.add_argument("--sums", type=Path, help="the release's SHA256SUMS")
    building = commands.add_parser("build", help="build the app from the staged resources")
    building.add_argument("--platform", required=True, choices=sorted(SHIPPED))
    building.add_argument("--e2e", action="store_true", help="the -debug build scripts/desktop_web_e2e.py drives")
    commands.add_parser("vet", help="gofmt, go vet and go test for darwin, linux and windows")
    commands.add_parser("archive-key", help="name what a CLI archive of HEAD is built from")
    args = parser.parse_args(argv)
    if args.command == "stage":
        stage(args.archive.resolve(), args.sums.resolve() if args.sums else None)
    elif args.command == "build":
        build(args.platform, args.e2e)
    elif args.command == "archive-key":
        print(archive_key())
    else:
        vet()
    return 0


if __name__ == "__main__":
    sys.exit(main())
