"""Build, check and describe the artifacts of a markitai release.

`.github/workflows/release.yml` runs every subcommand; each also runs locally:

  version   check the tag, Cargo, Python, Markitai Web and server.json
            versions agree
  prepare-version  set a release's version everywhere it is written, for the
            release commit (Cargo, Cargo.lock, Python, npm, Markitai desktop's
            app.json, server.json, the help snapshot), then list what still
            names the old version
  notes     the GitHub Release notes: the tag's section of CHANGELOG.md
            (or its lead when long) and a link to the full changelog
  cli       build the CLI for one target and write its release archive
  wheel     build the Python wheel for one target (licenses supplemented)
  sdist     write the source distribution, with the vendored crates it needs
  smoke     extract a release archive and exercise the installed CLI
  smoke-wheel  install a wheel into a new venv and exercise it
  smoke-sdist  build a wheel from the sdist with pip and exercise it
  licenses  check every archive and wheel carries the same license set
  sums      write SHA256SUMS for the release assets (RELEASE-NOTES.md, the
            `notes` output, is one of them)

`release_build.py SUBCOMMAND -h` lists a subcommand's arguments; a target and
an output folder are options, as in

  release_build.py cli --target aarch64-apple-darwin --output dist
  release_build.py smoke --target aarch64-apple-darwin dist/markitai-cli-v*-aarch64-apple-darwin.tar.gz

Archives are `markitai-cli-v<version>-<target>.tar.gz` (`.zip` on Windows) with
the executables at the root: `markitai` and relative `markitai-mcp`
link on Unix, two EXEs on Windows, beside the license notices and offline
guides `ci_packages.py` defines. The setup scripts (`scripts/install/`) read
these names. Nothing here signs or publishes.
"""
from pathlib import Path, PurePosixPath
import argparse
import fnmatch
import hashlib
import io
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile

from ci_packages import (MACOS_MINIMUM, VISION_READER, _open_tar, apply_path_remap, apply_sqlite_trim_flags,
                         apply_target_flags, build_windows_shim, cli_attribution, doctor_probe, identity, mcp_probe,
                         package_attribution, pinned_maturin, supplement_wheel_licenses,
                         windows_cli_build, write_cli_zip, write_single_binary_tar)
from cli_documentation import cli_documentation
from executable_identity import WINDOWS_TARGETS, verify_target_executable, verify_windows_cli_runtime
from package_cli_target import macho_minimum, workspace_version

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "aarch64-apple-darwin": "macosx_11_0_arm64",
    "x86_64-apple-darwin": "macosx_11_0_x86_64",
    "x86_64-unknown-linux-gnu": "manylinux_2_28_x86_64",
    "aarch64-unknown-linux-gnu": "manylinux_2_28_aarch64",
    "x86_64-pc-windows-msvc": "win_amd64",
    "aarch64-pc-windows-msvc": "win_arm64",
}
# The oldest glibc the Linux builds (in the manylinux_2_28 image) may require.
GLIBC_FLOOR = (2, 28)
# Targets a release builds on another host: the x86_64 macOS archive and wheel
# are cross-compiled on the arm64 runners (same profile and minimum macOS),
# which are much faster, and release.yml exercises them on an Intel Mac.
CROSS_HOSTS = {"x86_64-apple-darwin": "aarch64-apple-darwin"}
SERVER_NAME = "io.github.Ynewtime/markitai"
REPOSITORY = "Ynewtime/markitai"
# GitHub refuses a Release body over 125,000 characters; the notes stay well
# under it.
NOTES_LIMIT = 100_000
# `notes` exits with this when the changelog has no section for the version.
NO_NOTES = 3
# What maturin's sdist leaves out but a build reads: the vendored crates the
# workspace patches in (Cargo.toml [patch.crates-io]; maturin follows path
# dependencies, not patches) and the files crates embed from outside their
# own directories (the workbench's vendored web assets, pricing provenance).
SDIST_EXTRA = ["vendor/anydoc", "vendor/htmd", "vendor/iwork", "vendor/lopdf", "vendor/pdf-inspector",
               "vendor/web", "licenses"]


def python_version(cargo):
    """The PEP 440 form of a Cargo version: 2.0.0-dev -> 2.0.0.dev0, 2.0.0-rc.1 -> 2.0.0rc1."""
    match = re.fullmatch(r"(\d+\.\d+\.\d+)(?:-(dev|alpha|beta|rc)(?:\.(\d+))?)?", cargo)
    if not match:
        raise ValueError(f"Not a release version: {cargo}")
    base, label, number = match.groups()
    if not label:
        return base
    suffix = {"dev": ".dev", "alpha": "a", "beta": "b", "rc": "rc"}[label]
    return f"{base}{suffix}{number or 0}"


def pyproject_version(text):
    section = None
    for line in text.splitlines():
        heading = re.match(r"\s*\[([^\]]+)\]\s*$", line)
        if heading:
            section = heading.group(1).strip()
            continue
        value = re.match(r'\s*version\s*=\s*"([^"]+)"', line)
        if section == "project" and value:
            return value.group(1)
    raise RuntimeError("bindings/python/pyproject.toml has no [project] version")


def check_versions(root, tag=None):
    """The versions every artifact carries, or an error naming the mismatch.

    server.json may lag on a development version (its committed entry names
    the next release); a tag must match it as well as Cargo and Python.
    """
    cargo = workspace_version((root / "Cargo.toml").read_text(encoding="utf-8"))
    python = pyproject_version((root / "bindings/python/pyproject.toml").read_text(encoding="utf-8"))
    errors = []
    if python != python_version(cargo):
        errors.append(f"bindings/python/pyproject.toml says {python}, Cargo.toml {cargo} "
                      f"(expected {python_version(cargo)})")
    web = json.loads((root / "desktop/native/app.json").read_text(encoding="utf-8")).get("version")
    if web != cargo:
        errors.append(f"desktop/native/app.json says {web}, Cargo.toml {cargo}")
    node = json.loads((root / "bindings/node/package.json").read_text(encoding="utf-8")).get("version")
    if node != npm_version(cargo):
        errors.append(f"bindings/node/package.json says {node}, Cargo.toml {cargo} "
                      f"(expected {npm_version(cargo)})")
    server = json.loads((root / "server.json").read_text(encoding="utf-8"))
    errors.extend(server_errors(server, python_version(cargo) if tag else None))
    if tag is not None and tag != f"v{cargo}":
        errors.append(f"Tag {tag} does not name the Cargo version {cargo} (expected v{cargo})")
    if errors:
        raise SystemExit("\n".join(errors))
    return {"version": cargo, "python_version": python, "prerelease": "-" in cargo,
            "server_version": server.get("version")}


def server_errors(server, version=None):
    """What the MCP Registry entry gets wrong for this repository's PyPI package."""
    errors = []
    if server.get("name") != SERVER_NAME:
        errors.append(f"server.json name is not {SERVER_NAME}")
    packages = server.get("packages")
    if not isinstance(packages, list) or len(packages) != 1:
        return errors + ["server.json must list exactly one package"]
    package = packages[0]
    if (package.get("registryType"), package.get("identifier")) != ("pypi", "markitai"):
        errors.append("server.json must point at the PyPI package markitai")
    if package.get("version") != server.get("version"):
        errors.append("server.json version and package version differ")
    if version is not None and server.get("version") != version:
        errors.append(f"server.json says {server.get('version')}, the release is {version}")
    expected_pin = f"markitai=={version if version is not None else server.get('version')}"
    runtime_args = package.get("runtimeArguments") or []
    from_args = [arg.get("value") for arg in runtime_args if isinstance(arg, dict) and arg.get("name") == "--from"]
    if from_args and any(val != expected_pin for val in from_args):
        errors.append(f"server.json --from pin {from_args} does not match {expected_pin}")
    readme = ROOT / "bindings/python/README.md"
    if f"mcp-name: {SERVER_NAME}" not in readme.read_text(encoding="utf-8"):
        errors.append("bindings/python/README.md lacks the MCP Registry's mcp-name marker")
    return errors


class MissingNotes(SystemExit):
    """The changelog has no section for the version (a dry run may go on without one)."""


def changelog_section(changelog, version, name="CHANGELOG.md"):
    """The heading of `## [version]` and its body, up to the next version heading."""
    lines = changelog.splitlines()
    heading = re.compile(r"^## \[" + re.escape(version) + r"\](?:\s|$)")
    for start, line in enumerate(lines):
        if heading.match(line):
            end = next((index for index in range(start + 1, len(lines)) if lines[index].startswith("## [")),
                       len(lines))
            body = "\n".join(lines[start + 1:end]).strip()
            if body:
                return line, body + "\n"
            break
    raise MissingNotes(f"{name} has no section for {version}")


def release_notes(changelog, version):
    """The body of `## [version]` up to the next version heading."""
    return changelog_section(changelog, version)[1]


def github_anchor(heading):
    """The fragment GitHub gives a Markdown heading: `## [2.0.0] - 2026-11-01` -> `200---2026-11-01`."""
    text = heading.lstrip("#").strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def release_body(changelog, version, repository=REPOSITORY, zh=False):
    """The GitHub Release text: the version's section and a link to the full changelog.

    GitHub refuses a Release body over 125,000 characters, after the tag is
    pushed. A section longer than NOTES_LIMIT is represented by its lead, the
    summary written between the version heading and its first `###`
    subsection; without a lead short enough, this fails.
    """
    heading, body = changelog_section(changelog, version, "CHANGELOG.zh.md" if zh else "CHANGELOG.md")
    base = f"https://github.com/{repository}/blob/v{version}"
    anchor = github_anchor(heading)
    if zh:
        link = (f"\n完整更新日志：[CHANGELOG.zh.md]({base}/CHANGELOG.zh.md#{anchor})"
                f"（[English]({base}/CHANGELOG.md#{anchor})）\n")
    else:
        link = (f"\nFull changelog: [CHANGELOG.md]({base}/CHANGELOG.md#{anchor}) "
                f"([中文]({base}/CHANGELOG.zh.md#{anchor}))\n")
    if len(body) + len(link) <= NOTES_LIMIT:
        return body + link
    lead = re.split(r"^### ", body, maxsplit=1, flags=re.MULTILINE)[0].strip()
    if not lead or len(lead) + len(link) + 1 > NOTES_LIMIT:
        raise SystemExit(f"The {version} section of CHANGELOG.md is {len(body):,} characters; a GitHub Release "
                         f"takes at most 125,000 and the release notes {NOTES_LIMIT:,}. Write a summary of "
                         f"under {NOTES_LIMIT:,} characters between `{heading}` and its first `###` "
                         "subsection: the Release shows it with a link to the full section.")
    return lead + "\n" + link


# Files that keep naming a development version on purpose: tests and examples
# of version parsing, the private workbench package (its version is unused and
# feeds the bundle's source digest), the contributor protocol, released history
# and the site tooling/changelogs under docs/. Cargo.lock and vendor/ also hold
# other packages' versions; `cargo update --workspace` sets the workspace's.
STALE_VERSION_EXEMPT = ("*.test.ts", "scripts/test_*.py", "scripts/release_build.py", "AGENTS.md",
                        "CHANGELOG.md", "CHANGELOG.zh.md", "docs/.vitepress/*", "docs/changelog/*",
                        # Benchmark pages intentionally record historical baseline versions.
                        "docs/*-benchmarks.md", "docs/zh/*-benchmarks.md",
                        "docs/tests/*", "docs/package.json", "docs/bun.lock", "Cargo.lock", "vendor/*",
                        "crates/markitai-cli/src/server/web/package.json",
                        "crates/markitai-cli/src/server/web/bun.lock")

# Files that `prepare_version` itself updates; excluded from the preflight scan so
# stale references elsewhere abort before mutating the checkout.
PREPARED_VERSION_FILES = ("Cargo.toml", "bindings/python/pyproject.toml", "bindings/node/package.json",
                          "desktop/native/app.json", "server.json",
                          "crates/markitai-cli/tests/fixtures/help_en.txt")


def npm_version(cargo):
    """The npm form of a Cargo version: 2.0.0-dev -> 2.0.0-dev.0; others as they are."""
    return f"{cargo}.0" if re.fullmatch(r"\d+\.\d+\.\d+-[a-z]+", cargo) else cargo


def _render_replace_once(path, pattern, replacement):
    text = path.read_text(encoding="utf-8")
    new, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise SystemExit(f"{path}: no version to set")
    return new.encode("utf-8")


def _render_versions(root, version):
    """Validate and render every manifest update in memory before writing any file."""
    pinned = python_version(version)
    old = workspace_version((root / "Cargo.toml").read_text(encoding="utf-8"))
    updates = {
        root / "Cargo.toml": _render_replace_once(
            root / "Cargo.toml", r'(^\[workspace\.package\][^\[]*?^version\s*=\s*")[^"]+(")',
            rf"\g<1>{version}\g<2>"),
        root / "bindings/python/pyproject.toml": _render_replace_once(
            root / "bindings/python/pyproject.toml", r'(^\[project\][^\[]*?^version\s*=\s*")[^"]+(")',
            rf"\g<1>{pinned}\g<2>"),
        root / "bindings/node/package.json": _render_replace_once(
            root / "bindings/node/package.json", r'^(  "version": ")[^"]+(")',
            rf"\g<1>{npm_version(version)}\g<2>"),
        root / "desktop/native/app.json": _render_replace_once(
            root / "desktop/native/app.json", r'^(  "version": ")[^"]+(")',
            rf"\g<1>{version}\g<2>"),
    }
    server_path = root / "server.json"
    try:
        server = json.loads(server_path.read_text(encoding="utf-8"))
        server["version"] = pinned
        server["packages"][0]["version"] = pinned
        for argument in server["packages"][0].get("runtimeArguments", []):
            if argument.get("name") == "--from":
                argument["value"] = f"markitai=={pinned}"
    except (OSError, json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
        raise SystemExit(f"{server_path}: invalid server.json: {error}") from None
    updates[server_path] = (json.dumps(server, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return old, updates


def set_versions(root, version):
    """Write `version` into every manifest a release reads; returns the old Cargo version."""
    old, updates = _render_versions(root, version)
    for path, content in updates.items():
        path.write_bytes(content)
    return old


def stale_versions(root, old, exclude=()):
    """Tracked files outside STALE_VERSION_EXEMPT (and `exclude`) that still name the old version, with line numbers."""
    spellings = sorted({old, python_version(old), npm_version(old)}, key=len, reverse=True)
    # Not part of a longer number: 192.0.0.8 does not name 2.0.0.
    pattern = re.compile(r"(?<![\d.])(?:" + "|".join(map(re.escape, spellings)) + r")(?!\d|\.\d)")
    excluded = set(exclude)
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode("utf-8").split("\0")
    found = []
    for name in filter(None, names):
        path = root / name
        if name in excluded:
            continue
        if any(PurePosixPath(name).match(glob) or fnmatch.fnmatch(name, glob) for glob in STALE_VERSION_EXEMPT):
            continue
        if not path.is_file() or path.is_symlink():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        text = data.decode("utf-8", errors="replace")
        found.extend(f"{name}:{text.count(chr(10), 0, match.start()) + 1}: {match.group(0)}"
                     for match in pattern.finditer(text))
    return found


def prepare_version(root, version, run_cargo=True):
    """The mechanical half of a release commit; the CHANGELOG move and the guides are by hand."""
    if version.startswith("v"):
        version = version[1:]
    if version.endswith("-dev"):
        raise SystemExit(f"{version} is a development version, not a release")
    if run_cargo and os.name == "nt":
        raise SystemExit("prepare-version with cargo help-snapshot refresh requires macOS or Linux "
                         "(help_language.rs is Unix-only)")
    python_version(version)
    old = workspace_version((root / "Cargo.toml").read_text(encoding="utf-8"))
    if old == version:
        raise SystemExit(f"The workspace is already at {version}")
    stale = stale_versions(root, old, exclude=PREPARED_VERSION_FILES)
    for line in stale:
        print(line)
    if stale:
        raise SystemExit(f"{len(stale)} lines still name {old}; update them before running prepare-version")
    old, updates = _render_versions(root, version)
    tracked_paths = [root / rel for rel in (*PREPARED_VERSION_FILES, "Cargo.lock")]
    originals = {path: (path.read_bytes() if path.exists() else None) for path in tracked_paths}
    try:
        for path, content in updates.items():
            path.write_bytes(content)
        if run_cargo:
            # Only the workspace's own entries in Cargo.lock change.
            run(["cargo", "update", "--workspace"], cwd=root)
            run(["cargo", "test", "--locked", "-p", "markitai-cli", "--test", "integration", "--",
                 "help_language::english_help_is_unchanged"],
                cwd=root, env={**os.environ, "MARKITAI_UPDATE_HELP_SNAPSHOT": "1"})
        check_versions(root, f"v{version}")
        stale = stale_versions(root, old)
        for line in stale:
            print(line)
        if stale:
            raise SystemExit(f"{len(stale)} lines still name {old}; update them in the release commit")
    except BaseException:
        for path, data in originals.items():
            if data is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(data)
        raise
    print(f"Set {old} -> {version}; now move the release notes into CHANGELOG.md and CHANGELOG.zh.md "
          "(docs/ci.md#the-release-commit).")


UNIX_ARCHIVE_COMPRESSIONS = ("gz", "xz", "zst")


def archive_name(version, target, compression="gz"):
    if target in WINDOWS_TARGETS:
        return f"markitai-cli-v{version}-{target}.zip"
    if compression not in UNIX_ARCHIVE_COMPRESSIONS:
        raise ValueError(f"Unsupported archive compression: {compression}")
    return f"markitai-cli-v{version}-{target}.tar.{compression}"


def glibc_requirement(path):
    """The newest GLIBC_x.y symbol version an ELF executable names."""
    found = {tuple(int(part) for part in match.split(b"."))
             for match in re.findall(rb"GLIBC_(\d+\.\d+(?:\.\d+)?)\x00", path.read_bytes())}
    return max(found) if found else None


def isolated_environment(work):
    for name in ["state", "home", "tmp"]:
        (work / name).mkdir(exist_ok=True)
    environment = dict(os.environ, MARKITAI_HOME=str(work / "state"), HOME=str(work / "home"),
                       USERPROFILE=str(work / "home"), MARKITAI_LANG="en", TMPDIR=str(work / "tmp"),
                       TMP=str(work / "tmp"), TEMP=str(work / "tmp"))
    for key in ["PYTHONPATH", "PYTHONHOME", "CARGO_BUILD_TARGET", "MARKITAI_CONFIG"]:
        environment.pop(key, None)
    return environment


def build_environment():
    """The caller's toolchain with build paths remapped out of the binaries."""
    environment = dict(os.environ)
    environment.setdefault("CARGO_HOME", str(Path.home() / ".cargo"))
    environment.setdefault("RUSTUP_HOME", str(Path.home() / ".rustup"))
    environment.pop("CARGO_BUILD_TARGET", None)
    # The build time the binaries report is the commit's, as for a reproduced build.
    if "SOURCE_DATE_EPOCH" not in environment:
        environment["SOURCE_DATE_EPOCH"] = capture(["git", "log", "-1", "--format=%ct"], cwd=ROOT).strip()
    apply_path_remap(environment, ROOT)
    apply_sqlite_trim_flags(environment)
    return environment


def run(command, **options):
    command = [str(part) for part in command]
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, check=True, **options)


def capture(command, **options):
    """A command's standard output; a failure shows what it printed."""
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=300, **options)
    if result.returncode:
        raise SystemExit(f"{command[0]} exited {result.returncode}\n--- stdout\n{result.stdout}"
                         f"\n--- stderr\n{result.stderr}")
    return result.stdout


def host_target():
    return next(line.split(": ", 1)[1] for line in capture(["rustc", "-vV"]).splitlines()
                if line.startswith("host: "))


def check_build_host(target, host):
    """A release builds `target` on its own host, or on the one CROSS_HOSTS names."""
    if host != target and CROSS_HOSTS.get(target) != host:
        hosts = " or ".join([target, *([CROSS_HOSTS[target]] if target in CROSS_HOSTS else [])])
        raise SystemExit(f"Release builds for {target} run on {hosts}; this host is {host}")


def check_macos_extension(wheel, target, minimum):
    """A macOS wheel's native extension is built for `target` and records `minimum` macOS."""
    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory() as directory:
        names = [name for name in archive.namelist() if name.endswith(".so")]
        if len(names) != 1:
            raise SystemExit(f"{Path(wheel).name} holds {len(names)} native extensions, not 1")
        extension = Path(directory) / "extension.so"
        extension.write_bytes(archive.read(names[0]))
        verify_target_executable(extension, target)
        found = macho_minimum(extension)
    if found != minimum:
        raise SystemExit(f"{names[0]} records macOS {found}, not {minimum}")


def build_cli(target, output, compression="gz", also_xz=False):
    if target not in TARGETS:
        raise SystemExit(f"Not a release target: {target}")
    check_build_host(target, host_target())
    output.mkdir(parents=True, exist_ok=True)
    environment = apply_target_flags(build_environment(), target)
    windows = target in WINDOWS_TARGETS
    if windows:
        command, environment, release = windows_cli_build(ROOT, target, environment)
    else:
        if target.endswith("-apple-darwin"):
            environment.setdefault("MACOSX_DEPLOYMENT_TARGET", MACOS_MINIMUM)
        command = ["cargo", "build", "--release", "--locked", "-p", "markitai-cli", "--bin", "markitai",
                   "--target", target]
        base = Path(environment.get("CARGO_TARGET_DIR", ROOT / "target"))
        release = (base if base.is_absolute() else ROOT / base) / target / "release"
    run(command, cwd=ROOT, env=environment)
    binary = release / ("markitai.exe" if windows else "markitai")
    info = verify_target_executable(binary, target)
    if windows:
        verify_windows_cli_runtime(binary, target)
    elif target.endswith("-apple-darwin"):
        minimum = macho_minimum(binary)
        if minimum != environment["MACOSX_DEPLOYMENT_TARGET"]:
            raise SystemExit(f"The executable records macOS {minimum}, not {environment['MACOSX_DEPLOYMENT_TARGET']}")
        info["minimum_macos"] = minimum
    else:
        glibc = glibc_requirement(binary)
        if glibc is None or glibc > GLIBC_FLOOR:
            raise SystemExit(f"The executable needs glibc {glibc}; release builds stay at or below "
                             f"{'.'.join(map(str, GLIBC_FLOOR))} (build in the manylinux_2_28 image)")
        info["glibc"] = ".".join(map(str, glibc))
    version = workspace_version((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    archive = output / archive_name(version, target, compression)
    if archive.exists():
        archive.unlink()
    licenses = release_attribution(ROOT)
    documentation = cli_documentation(ROOT)
    extra_archives = []
    if windows:
        # Tiny (~4 KiB) zero-CRT Win32 launcher shim for markitai-mcp.exe
        # avoids duplicating the full ~50 MB markitai.exe inside the non-solid ZIP.
        shim = build_windows_shim(ROOT, target, release, environment)
        write_cli_zip(binary, archive, licenses, True, documentation, mcp=shim)
    else:
        write_single_binary_tar(binary, archive, licenses, documentation)
        if also_xz and compression != "xz":
            xz_archive = output / archive_name(version, target, "xz")
            if xz_archive.exists():
                xz_archive.unlink()
            write_single_binary_tar(binary, xz_archive, licenses, documentation)
            extra_archives.append(xz_archive)
    summary = {"archive": archive.name, **identity(archive), "executable": {**identity(binary), **info}}
    if extra_archives:
        summary["extra_archives"] = [{"archive": extra.name, **identity(extra)} for extra in extra_archives]
    print(json.dumps(summary, indent=2), flush=True)
    return archive


def release_attribution(root):
    """The license notices every CLI archive and wheel carries. A wheel embeds
    and serves the same workbench (web libraries, the Inter font) as the CLI,
    so it carries the CLI's set: the archive root, the wheel's
    `.dist-info/licenses/`."""
    return cli_attribution(root, package_attribution(root))


def archive_attribution(archive):
    """The attribution files of a CLI archive: everything but the executables and guides."""
    skip = {"markitai", "markitai-mcp", "markitai.exe", "markitai-mcp.exe",
            *cli_documentation(ROOT)}
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as bundle:
            return {item.filename: bundle.read(item) for item in bundle.infolist()
                    if not item.is_dir() and item.filename not in skip}
    with _open_tar(archive, "r") as bundle:
        return {member.name: bundle.extractfile(member).read() for member in bundle.getmembers()
                if member.isfile() and member.name not in skip}


def wheel_attribution(wheel):
    """The files under a wheel's `.dist-info/licenses/`, by their path below it."""
    with zipfile.ZipFile(wheel) as bundle:
        found = {}
        for name in bundle.namelist():
            head, separator, relative = name.partition(".dist-info/licenses/")
            if separator and "/" not in head and relative and not name.endswith("/"):
                found[relative] = bundle.read(name)
        return found


def attribution_differences(label, found, expected):
    """What `found` lacks, adds or changes against `expected`, as messages."""
    problems = [f"{label} lacks {name}" for name in sorted(expected.keys() - found.keys())]
    problems += [f"{label} has unexpected {name}" for name in sorted(found.keys() - expected.keys())]
    problems += [f"{label} has a different {name}" for name in sorted(expected.keys() & found.keys())
                 if found[name] != expected[name]]
    return problems


def check_release_licenses(directory, version=None):
    """Every CLI archive and wheel in `directory` carries the same license set, the checkout's.

    Desktop installer files (`.dmg`, `markitai-*.msi`, `.deb`,
    `markitai-<ver>-linux-*.tar.gz`) in `directory` are ignored here.
    """
    version = version or workspace_version((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    expected = release_attribution(ROOT)
    problems, checked = [], []
    for target, tag in TARGETS.items():
        candidates = ([directory / archive_name(version, target)] if target in WINDOWS_TARGETS
                      else [directory / archive_name(version, target, c) for c in UNIX_ARCHIVE_COMPRESSIONS])
        wheel = directory / f"markitai-{python_version(version)}-cp310-abi3-{tag}.whl"
        sets = {}
        for archive in candidates:
            if archive.is_file():
                sets[archive.name] = archive_attribution(archive)
        if wheel.is_file():
            sets[wheel.name] = wheel_attribution(wheel)
        for name, found in sets.items():
            problems += attribution_differences(name, found, expected)
            checked.append(name)
        if len(sets) >= 2:
            items = list(sets.items())
            first_name, first_set = items[0]
            for other_name, other_set in items[1:]:
                if first_set != other_set:
                    problems.append(f"{first_name} and {other_name} carry different license sets")
    if not checked:
        raise SystemExit(f"No release archives or wheels for {version} in {directory}")
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"{len(checked)} packages carry the same {len(expected)} license files: " + ", ".join(checked))


def _safe_member(name):
    path = PurePosixPath(name)
    return (name and not path.is_absolute() and path.as_posix() == name.rstrip("/")
            and not any(part in {"", ".", ".."} for part in path.parts) and "\\" not in name)


def extract_release_archive(archive, destination):
    """Check a release archive's shape the way a user receives it, then extract it.

    Only the CLI names are executables; the only links are the Unix aliases.
    """
    destination.mkdir(parents=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as bundle:
            names = bundle.namelist()
            if len(names) != len(set(names)) or not all(_safe_member(name) for name in names):
                raise SystemExit("The ZIP has duplicate or unsafe member names")
            for required in ["markitai.exe", "markitai-mcp.exe", "LICENSE", "NOTICE"]:
                if required not in names:
                    raise SystemExit(f"The ZIP lacks {required} at its root")
            for item in bundle.infolist():
                if stat.S_ISLNK(item.external_attr >> 16):
                    raise SystemExit("A Windows ZIP carries no links")
            bundle.extractall(destination)
        return {"members": len(names)}
    with _open_tar(archive, "r") as bundle:
        members = bundle.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)) or not all(_safe_member(name) for name in names):
            raise SystemExit("The archive has duplicate or unsafe member names")
        for member in members:
            if member.issym():
                if member.name != "markitai-mcp" or member.linkname != "markitai":
                    raise SystemExit(f"Unexpected link {member.name} -> {member.linkname}")
            elif not member.isfile():
                raise SystemExit(f"Unexpected member type: {member.name}")
            elif member.mode & 0o111 and member.name != "markitai":
                raise SystemExit(f"Only markitai is executable, not {member.name}")
        for required in ["markitai", "markitai-mcp", "LICENSE", "NOTICE"]:
            if required not in names:
                raise SystemExit(f"The archive lacks {required} at its root")
        if bundle.getmember("markitai").mode & 0o777 != 0o755:
            raise SystemExit("markitai is not mode 0755")
        bundle.extractall(destination, filter="tar")
    return {"members": len(names)}


def smoke_commands(markitai, mcp, version, work, environment, windows):
    """The installed-package probes ci_packages runs, on whichever entry points the package installs."""
    results = {}
    reported = capture([markitai, "--version"], cwd=work, env=environment).strip()
    if reported.split()[-1:] != [version]:
        raise SystemExit(f"markitai --version reported {reported!r}, not {version}")
    results["markitai"] = reported
    help_text = capture([mcp, "--help"], cwd=work, env=environment)
    if "mcp" not in help_text.lower() or "Commands:" in help_text:
        raise SystemExit("markitai-mcp did not select the MCP command")
    source = work / "source.md"
    source.write_text("# Release package\n\nHello 世界.\n", encoding="utf-8")
    converted = subprocess.run([str(markitai), str(source), "--pure"], cwd=work, env=environment,
                               capture_output=True, timeout=300).stdout.decode("utf-8")
    if converted.replace("\r\n", "\n") != source.read_text(encoding="utf-8"):
        raise SystemExit("markitai changed plain Unicode Markdown")
    results["mcp"] = mcp_probe(mcp, work, environment, work / "mcp.log")["tools"]
    doctor = doctor_probe(markitai, work, environment, work / "doctor.log")
    results["doctor"] = {"exit_code": doctor["exit_code"],
                         "checks": {name: check.get("status") for name, check in doctor["checks"].items()}}
    return results


def smoke_archive(archive, target):
    version = workspace_version((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    allowed = ({archive_name(version, target)} if target in WINDOWS_TARGETS
               else {archive_name(version, target, c) for c in UNIX_ARCHIVE_COMPRESSIONS})
    if archive.name not in allowed:
        raise SystemExit(f"{archive.name} is not {archive_name(version, target)}")
    windows = target in WINDOWS_TARGETS
    with tempfile.TemporaryDirectory(prefix="markitai-smoke-") as directory:
        work = Path(directory)
        install = work / "安装 with spaces"
        shape = extract_release_archive(archive, install)
        problems = attribution_differences(archive.name, archive_attribution(archive), release_attribution(ROOT))
        if problems:
            raise SystemExit("\n".join(problems))
        extension = ".exe" if windows else ""
        names = [install / (name + extension) for name in ["markitai", "markitai-mcp"]]
        verify_target_executable(names[0], target)
        if windows:
            for path in names:
                verify_windows_cli_runtime(path, target)
        results = smoke_commands(*names, version, work, isolated_environment(work), windows)
    print(json.dumps({"archive": archive.name, **identity(archive), **shape, "probes": results}, indent=2,
                     ensure_ascii=False))


def build_wheel(target, output):
    if target not in TARGETS:
        raise SystemExit(f"Not a release target: {target}")
    pinned = pinned_maturin((ROOT / "bindings/python/pyproject.toml").read_text(encoding="utf-8"))
    found = capture(["maturin", "--version"]).split()
    if found[-1:] != [pinned]:
        raise SystemExit(f"Release wheels are built with maturin {pinned}, not {' '.join(found)}")
    output.mkdir(parents=True, exist_ok=True)
    environment = apply_target_flags(build_environment(), target)
    check_build_host(target, host_target())
    command = ["maturin", "build", "--release", "--locked", "--target", target,
               "--interpreter", sys.executable]
    if target.endswith("-apple-darwin"):
        environment.setdefault("MACOSX_DEPLOYMENT_TARGET", MACOS_MINIMUM)
    if "-linux-" in target:
        command += ["--compatibility", "manylinux_2_28"]
    with tempfile.TemporaryDirectory(prefix="markitai-wheel-") as directory:
        run([*command, "--out", directory], cwd=ROOT / "bindings/python", env=environment)
        built = list(Path(directory).glob("*.whl"))
        if len(built) != 1:
            raise SystemExit(f"maturin wrote {len(built)} wheels")
        expected = f"-cp310-abi3-{TARGETS[target]}.whl"
        if not built[0].name.endswith(expected):
            raise SystemExit(f"{built[0].name} is not a {expected[1:]} wheel")
        programs = None
        if target.endswith("-apple-darwin"):
            check_macos_extension(built[0], target, environment["MACOSX_DEPLOYMENT_TARGET"])
            # What the library reads with Vision through (docs/ocr.md).
            run(["cargo", "build", "--release", "--locked", "-p", VISION_READER, "--target", target],
                cwd=ROOT, env=environment)
            products = Path(environment.get("CARGO_TARGET_DIR", ROOT / "target")) / target / "release"
            programs = {f"markitai/{VISION_READER}": products / VISION_READER}
        wheel = output / built[0].name
        if wheel.exists():
            wheel.unlink()
        supplement_wheel_licenses(built[0], wheel, release_attribution(ROOT), ROOT, programs)
    print(json.dumps({"wheel": wheel.name, **identity(wheel)}, indent=2), flush=True)
    return wheel


def smoke_wheel(wheel, python, run_tests, release=True):
    """`release`: a wheel `wheel` built, which carries the release license set
    (pip's wheel from the sdist has only maturin's)."""
    version = workspace_version((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    problems = release and attribution_differences(wheel.name, wheel_attribution(wheel), release_attribution(ROOT))
    if problems:
        raise SystemExit("\n".join(problems))
    with tempfile.TemporaryDirectory(prefix="markitai-wheel-smoke-") as directory:
        work = Path(directory)
        environment = isolated_environment(work)
        venv = work / "venv"
        run([python, "-m", "venv", venv], env=environment)
        windows = os.name == "nt"
        scripts = venv / ("Scripts" if windows else "bin")
        interpreter = scripts / ("python.exe" if windows else "python")
        run([interpreter, "-m", "pip", "install", "--no-index", "--no-deps", "--disable-pip-version-check", wheel],
            env=environment)
        extension = ".exe" if windows else ""
        commands = [scripts / (name + extension) for name in ["markitai", "markitai-mcp"]]
        results = smoke_commands(*commands, version, work, environment, windows)
        if release and sys.platform == "darwin":
            where = capture([interpreter, "-c", "import markitai, os; print(os.path.dirname(markitai.__file__))"],
                            cwd=work, env=environment).strip()
            run([Path(where) / VISION_READER], cwd=work, env=environment, stdin=subprocess.DEVNULL)
            results["vision_reader"] = "ran"
        probe = ("import markitai, sys; result = markitai.convert(sys.argv[1]);"
                 " print(markitai.__version__); print(result.markdown, end='')")
        source = work / "api.md"
        source.write_text("# Python API\n\nHello 世界.\n", encoding="utf-8")
        # Python writes a pipe in the locale's encoding (cp1252 on Windows),
        # which has no 世界; the probe reads its answer as UTF-8.
        lines = capture([interpreter, "-c", probe, source], cwd=work,
                        env={**environment, "PYTHONIOENCODING": "utf-8"}).splitlines()
        if lines[0] != version or "Hello 世界." not in "\n".join(lines[1:]):
            raise SystemExit(f"The Python API answered {lines!r}")
        results["python_api"] = lines[0]
        if run_tests:
            environment["MARKITAI_TEST_NUMBERS_FIXTURES"] = str(
                ROOT / "crates/markitai-core/src/formats/numbers/fixtures")
            run([interpreter, "-m", "unittest", "discover", "-s", ROOT / "bindings/python/tests", "-v"],
                cwd=work, env=environment)
            results["python_tests"] = "passed"
    print(json.dumps({"wheel": wheel.name, **identity(wheel), "probes": results}, indent=2, ensure_ascii=False))


def smoke_sdist(sdist, python):
    """pip builds a wheel from the sdist alone (Rust needed), then the wheel's probes run."""
    with tempfile.TemporaryDirectory(prefix="markitai-sdist-smoke-") as directory:
        work = Path(directory)
        environment = build_environment()
        # Built outside the checkout, so only what the sdist carries is used.
        environment["CARGO_TARGET_DIR"] = str(work / "target")
        # This wheel is thrown away immediately after smoke_wheel; disable fat LTO so
        # sdist self-containment verification stays fast without touching published builds.
        environment["CARGO_PROFILE_RELEASE_LTO"] = "off"
        environment["CARGO_PROFILE_RELEASE_CODEGEN_UNITS"] = "16"
        if sys.platform == "darwin" and platform.machine() == "arm64":
            apply_target_flags(environment, "aarch64-apple-darwin")
        run([python, "-m", "pip", "wheel", "--no-deps", "--no-binary", "markitai", "--wheel-dir", work / "wheels",
             sdist], cwd=work, env=environment)
        built = list((work / "wheels").glob("markitai-*.whl"))
        if len(built) != 1:
            raise SystemExit(f"pip built {len(built)} wheels from the sdist")
        smoke_wheel(built[0], python, run_tests=False, release=False)


def tracked_files(directory):
    names = subprocess.check_output(["git", "ls-files", "-z", "--", directory], cwd=ROOT)
    return [os.fsdecode(name) for name in names.split(b"\0") if name]


def build_sdist(output):
    """maturin's sdist plus SDIST_EXTRA and the license notices.

    maturin 1.15 copies each crate's own files and its path dependencies,
    so its sdist alone cannot build.
    """
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="markitai-sdist-") as directory:
        run(["maturin", "sdist", "--out", directory], cwd=ROOT / "bindings/python")
        built = list(Path(directory).glob("*.tar.gz"))
        if len(built) != 1:
            raise SystemExit(f"maturin wrote {len(built)} sdists")
        sdist = output / built[0].name
        if sdist.exists():
            sdist.unlink()
        prefix = built[0].name[:-len(".tar.gz")]
        extra = {relative: (ROOT / relative).read_bytes()
                 for directory in SDIST_EXTRA for relative in tracked_files(directory)}
        for name, content in package_attribution(ROOT).items():
            extra.setdefault(name, content)
        with tarfile.open(built[0], "r:gz") as original, tarfile.open(sdist, "x:gz", format=tarfile.PAX_FORMAT) as result:
            present = set()
            for member in original.getmembers():
                present.add(member.name)
                result.addfile(member, original.extractfile(member) if member.isfile() else None)
            for relative, content in sorted(extra.items()):
                name = f"{prefix}/{relative}"
                if name in present:
                    continue
                info = tarfile.TarInfo(name)
                info.size = len(content)
                info.mode = 0o644
                result.addfile(info, io.BytesIO(content))
    print(json.dumps({"sdist": sdist.name, **identity(sdist), "added": len(extra)}, indent=2), flush=True)
    return sdist


# The release notes as assets, from CHANGELOG.md and CHANGELOG.zh.md:
# `markitai update` and the server read their first lines (at most 16 KiB)
# for the release's one-line description, the Chinese one in Chinese.
NOTES_ASSET = "RELEASE-NOTES.md"
NOTES_ZH_ASSET = "RELEASE-NOTES.zh.md"


def deb_version(version):
    """Debian package version for `version`: a pre-release sorts before its release with `~`."""
    release, dash, pre = version.removeprefix("v").partition("-")
    return (release + ("~" + pre.replace("-", ".") if dash else "")).replace("+", "~")


def desktop_assets(version):
    """Desktop installer packages shipped alongside CLI archives and wheels in a GitHub Release."""
    return {
        f"markitai-{version}-arm64.dmg",
        f"markitai-{version}-amd64.msi",
        f"markitai_{deb_version(version)}_amd64.deb",
        f"markitai-{version}-linux-amd64.tar.gz",
    }


def expected_assets(version, include_xz=False):
    """Every file a release carries besides SHA256SUMS: archives, wheels, the sdist, desktop packages, the notes."""
    python = python_version(version)
    names = {archive_name(version, target) for target in TARGETS}
    if include_xz:
        names |= {archive_name(version, target, "xz") for target in TARGETS if target not in WINDOWS_TARGETS}
    names |= {f"markitai-{python}-cp310-abi3-{tag}.whl" for tag in TARGETS.values()}
    names.add(f"markitai-{python}.tar.gz")
    names |= desktop_assets(version)
    names |= {NOTES_ASSET, NOTES_ZH_ASSET}
    return names


def write_sums(directory, version=None, include_xz=False):
    """`sha256sum -c`-compatible lines for every file but SHA256SUMS itself;
    with `version`, exactly the assets that release carries."""
    files = sorted(path for path in directory.iterdir() if path.is_file() and path.name != "SHA256SUMS")
    if not files:
        raise SystemExit(f"No release assets in {directory}")
    if version is not None:
        found = {path.name for path in files}
        expected = expected_assets(version, include_xz=include_xz)
        if found != expected:
            raise SystemExit(f"Release assets differ: missing {sorted(expected - found)}, "
                             f"unexpected {sorted(found - expected)}")
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files]
    (directory / "SHA256SUMS").write_text("".join(lines), encoding="utf-8", newline="\n")
    print("".join(lines), end="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    version = commands.add_parser("version")
    version.add_argument("--tag")
    version.add_argument("--github-output", type=Path)
    prepare = commands.add_parser("prepare-version", help="set the release version for the release commit")
    prepare.add_argument("version", help="X.Y.Z (or X.Y.Z-rc.N)")
    notes = commands.add_parser("notes")
    notes.add_argument("--version", required=True)
    notes.add_argument("--output", type=Path, required=True)
    notes.add_argument("--lang", choices=["en", "zh"], default="en", help="zh: from CHANGELOG.zh.md")
    target = "a Rust target triple, such as x86_64-unknown-linux-gnu"
    for name, what in [("cli", "the release archive"), ("wheel", "the wheel")]:
        command = commands.add_parser(name, description=f"Build {what} for one target.")
        command.add_argument("--target", required=True, help=target)
        command.add_argument("--output", type=Path, required=True, metavar="DIR",
                             help=f"the folder {what} is written to (made if missing)")
        if name == "cli":
            command.add_argument("--compression", choices=UNIX_ARCHIVE_COMPRESSIONS, default="gz",
                                 help="Unix tar compression format (default: gz; xz/zst for smaller archives)")
            command.add_argument("--also-xz", action="store_true",
                                 help="also emit a companion .tar.xz alongside a Unix .tar.gz archive")
    sdist = commands.add_parser("sdist")
    sdist.add_argument("--output", type=Path, required=True, metavar="DIR",
                       help="the folder the source distribution is written to (made if missing)")
    smoke = commands.add_parser("smoke", description="Extract a release archive and exercise the installed CLI.")
    smoke.add_argument("--target", required=True, help="the archive's target triple")
    smoke.add_argument("archives", nargs="+", type=Path,
                       help="one or more markitai-cli-v<version>-<target> archives that `cli` wrote")
    wheel_smoke = commands.add_parser("smoke-wheel")
    wheel_smoke.add_argument("--python", default=sys.executable)
    wheel_smoke.add_argument("--no-tests", action="store_true", help="skip bindings/python/tests")
    wheel_smoke.add_argument("wheel", type=Path)
    sdist_smoke = commands.add_parser("smoke-sdist")
    sdist_smoke.add_argument("--python", default=sys.executable)
    sdist_smoke.add_argument("sdist", type=Path)
    licenses = commands.add_parser("licenses")
    licenses.add_argument("--version", help="the release's version (default: Cargo's)")
    licenses.add_argument("directory", type=Path)
    sums = commands.add_parser("sums")
    sums.add_argument("--version", help="require exactly this release's assets")
    sums.add_argument("--dual-xz", action="store_true",
                      help="require both .tar.gz and .tar.xz for Unix targets")
    sums.add_argument("directory", type=Path)
    args = parser.parse_args(argv)

    if args.command == "version":
        result = check_versions(ROOT, args.tag)
        print(json.dumps(result, indent=2))
        if args.github_output:
            with args.github_output.open("a", encoding="utf-8") as stream:
                for key, value in result.items():
                    stream.write(f"{key}={str(value).lower() if isinstance(value, bool) else value}\n")
    elif args.command == "prepare-version":
        prepare_version(ROOT, args.version)
    elif args.command == "notes":
        try:
            zh = args.lang == "zh"
            changelog = ROOT / ("CHANGELOG.zh.md" if zh else "CHANGELOG.md")
            body = release_body(changelog.read_text(encoding="utf-8"), args.version,
                                os.environ.get("GITHUB_REPOSITORY", REPOSITORY), zh)
        except MissingNotes as missing:
            print(missing, file=sys.stderr)
            return NO_NOTES
        args.output.write_text(body, encoding="utf-8")
    elif args.command == "cli":
        build_cli(args.target, args.output.resolve(), compression=args.compression, also_xz=args.also_xz)
    elif args.command == "wheel":
        build_wheel(args.target, args.output.resolve())
    elif args.command == "sdist":
        build_sdist(args.output.resolve())
    elif args.command == "smoke":
        for archive in args.archives:
            smoke_archive(archive.resolve(), args.target)
    elif args.command == "smoke-wheel":
        smoke_wheel(args.wheel.resolve(), args.python, not args.no_tests)
    elif args.command == "smoke-sdist":
        smoke_sdist(args.sdist.resolve(), args.python)
    elif args.command == "licenses":
        check_release_licenses(args.directory, args.version)
    elif args.command == "sums":
        write_sums(args.directory, args.version, include_xz=args.dual_xz)
    return 0


if __name__ == "__main__":
    sys.exit(main())
