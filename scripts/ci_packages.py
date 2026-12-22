"""Build native artifacts and test installed Python/Node packages on one host.

The manifest records executed steps and omissions. It is not a release signature,
a portability promise, or proof that another matrix runner succeeded.
"""
from pathlib import Path
import argparse
import base64
import csv
import datetime
import hashlib
import io
import json
import os
import platform
import re
import shutil
import queue
import stat
import struct
import subprocess
import threading
import sys
import tarfile
import tempfile
import time
import zipfile

from ci_process import run_logged, write_summary
from pricing_attribution import pricing_files
from tailwind_attribution import tailwind_files
from license_overlay import upstream_files
from portable_attribution import portable_files
from executable_identity import WINDOWS_TARGETS, verify_target_executable, verify_windows_cli_runtime
from cli_documentation import cli_documentation, validate_documentation


def apply_path_remap(environment, root):
    """Add `--remap-path-prefix` so a shipped binary or wheel carries no build
    path: the checkout becomes relative (vendored crates stay `vendor/...`),
    the registry becomes `registry/...`, the toolchain `rustup/...`, and any
    remaining home path is stripped. Appended to the existing rustflags, never
    replacing them, so a config-level linker flag a build already uses is kept
    (`CARGO_ENCODED_RUSTFLAGS` wins over config only for flags Cargo reads from
    the environment, and this merges rather than clearing it). Later rules win
    in rustc, so the most specific prefix is last.
    """
    cargo_home = Path(environment.get("CARGO_HOME", Path.home() / ".cargo"))
    rustup_home = Path(environment.get("RUSTUP_HOME", Path.home() / ".rustup"))
    # Most general first; rustc applies the last matching rule.
    prefixes = [
        (str(Path.home()), ""),
        (str(root), ""),
        (str(rustup_home), "rustup"),
        (str(cargo_home / "registry"), "registry"),
    ]
    remap = []
    for source, replacement in prefixes:
        source = source.rstrip("/") + "/"
        remap.append(f"--remap-path-prefix={source}={replacement}{'/' if replacement else ''}")
    if "CARGO_ENCODED_RUSTFLAGS" in environment:
        existing = environment["CARGO_ENCODED_RUSTFLAGS"]
        flags = existing.split("\x1f") if existing else []
    else:
        flags = environment.get("RUSTFLAGS", "").split()
    environment.pop("RUSTFLAGS", None)
    environment["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([*flags, *remap])
    return environment


# The one target whose release builds take a flag of their own, and the flag.
MACOS_ARM64 = "aarch64-apple-darwin"
NO_MACHINE_OUTLINER = "-Cllvm-args=--enable-machine-outliner=never"


def apply_target_flags(environment, target):
    """Append the rustflags a release build for `target` takes, to those `apply_path_remap` set.

    Arm64 macOS builds keep LLVM's machine outliner off. The dependencies are compiled for size,
    which is where arm64 outlines, and the linker of Xcode 16.4 (ld-1167.5, on the macos-15
    runners) refuses a link in which an outlined function reads CoreFoundation's
    `_kCFAllocatorDefault` ("cannot delay-init"). Keeping the outliner off also makes LZMA
    release packages (`.tar.xz` and `ULMO` `.dmg`) ~350 KiB smaller because unique outlined
    branch offsets compress worse than repeated instruction sequences.
    """
    if target == MACOS_ARM64:
        flags = [flag for flag in environment.get("CARGO_ENCODED_RUSTFLAGS", "").split("\x1f") if flag]
        if NO_MACHINE_OUTLINER not in flags:
            environment["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([*flags, NO_MACHINE_OUTLINER])
    return environment


# Bundled libsqlite3-sys enables optional SQLite extensions that Markitai never
# uses (loadable extensions, FTS3/FTS5, R-Tree, STAT4, Soundex, dbstat vtab).
# libsqlite3-sys's build.rs requires `-D`/`-U` tokens in LIBSQLITE3_FLAGS and
# forwards them through `cc`, which translates them to `/D`/`/U` for MSVC cl.exe.
SQLITE_TRIM_FLAGS = (
    "-USQLITE_ENABLE_LOAD_EXTENSION",
    "-DSQLITE_OMIT_LOAD_EXTENSION",
    "-USQLITE_ENABLE_FTS3",
    "-USQLITE_ENABLE_FTS5",
    "-USQLITE_ENABLE_RTREE",
    "-USQLITE_ENABLE_STAT4",
    "-USQLITE_SOUNDEX",
    "-USQLITE_ENABLE_DBSTAT_VTAB",
)


def apply_sqlite_trim_flags(environment):
    """Trim unused SQLite features from bundled libsqlite3-sys (~312 KiB stripped)."""
    existing = environment.get("LIBSQLITE3_FLAGS", "").split()
    merged = list(existing)
    for flag in SQLITE_TRIM_FLAGS:
        if flag not in merged:
            merged.append(flag)
    environment["LIBSQLITE3_FLAGS"] = " ".join(merged)
    return environment


def windows_cli_build(root, target, environment):
    """Isolate the static CRT to CLI target artifacts, never binding/host builds.

    Explicit --target prevents these flags from reaching host proc-macros.
    Preserve Cargo's encoded-over-plain environment flag precedence and append
    our CRT choice last. No environment values are added to package evidence.
    """
    if target not in WINDOWS_TARGETS:
        raise ValueError("Static CLI CRT requires a supported Windows MSVC target")
    cli_environment = environment.copy()
    base = Path(environment.get("CARGO_TARGET_DIR", root / "target"))
    if not base.is_absolute():
        base = root / base
    directory = base / "cli-static-crt"
    if "CARGO_ENCODED_RUSTFLAGS" in environment:
        encoded = environment["CARGO_ENCODED_RUSTFLAGS"]
        flags = encoded.split("\x1f") if encoded else []
    else:
        # Cargo splits RUSTFLAGS on whitespace, without shell quote processing.
        target_flags = "CARGO_TARGET_" + target.upper().replace("-", "_") + "_RUSTFLAGS"
        flags = environment.get("RUSTFLAGS", environment.get(
            target_flags, environment.get("CARGO_BUILD_RUSTFLAGS", ""))).split()
    cli_environment.pop("RUSTFLAGS", None)
    cli_environment["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([*flags, "-Ctarget-feature=+crt-static"])
    cli_environment["CARGO_TARGET_DIR"] = str(directory)
    cli_environment.pop("CARGO_BUILD_TARGET", None)
    command = ["cargo", "build", "--release", "--locked", "-p", "markitai-cli", "--bin", "markitai",
               "--target", target, "--target-dir", str(directory)]
    return command, cli_environment, directory / target / "release"


def _workspace_package_version(root):
    """Read `[workspace.package].version` from the root `Cargo.toml`."""
    section = None
    for line in (Path(root) / "Cargo.toml").read_text(encoding="utf-8").splitlines():
        heading = re.match(r"\s*\[([^\]]+)\]\s*$", line)
        if heading:
            section = heading.group(1).strip()
            continue
        value = re.match(r'\s*version\s*=\s*"([^"]+)"\s*$', line)
        if section == "workspace.package" and value:
            return value.group(1)
    raise RuntimeError("The root Cargo.toml has no [workspace.package] version")


def _utf16_nul(text):
    return (text + "\0").encode("utf-16-le")


def _pad4(buf):
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\0" * (4 - rem))


def _encode_version_node(key, text_value, value, value_len, children=()):
    out = bytearray(6)
    out.extend(_utf16_nul(key))
    _pad4(out)
    out.extend(value)
    for child in children:
        _pad4(out)
        out.extend(child)
    struct.pack_into("<HHH", out, 0, len(out), value_len, 1 if text_value else 0)
    return bytes(out)


def build_windows_version_res(*, version, file_description, original_filename,
                              product_name="Markitai", company_name="Ynewtime",
                              legal_copyright="Copyright (c) 2026 Ynewtime"):
    """Encode a canonical Microsoft 32-bit `.res` file holding `VS_VERSION_INFO`."""
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if not match:
        raise ValueError(f"Unsupported version for Windows VS_VERSION_INFO: {version}")
    major, minor, patch = (int(group) for group in match.groups())
    file_ms = (major << 16) | minor
    file_ls = patch << 16
    fixed = struct.pack(
        "<13I",
        0xFEEF04BD,  # dwSignature
        0x00010000,  # dwStrucVersion
        file_ms,     # dwFileVersionMS
        file_ls,     # dwFileVersionLS
        file_ms,     # dwProductVersionMS
        file_ls,     # dwProductVersionLS
        0x0000003F,  # dwFileFlagsMask
        0,           # dwFileFlags
        0x00040004,  # VOS_NT_WINDOWS32
        0x00000001,  # VFT_APP
        0,           # dwFileSubtype
        0,           # dwFileDateMS
        0,           # dwFileDateLS
    )
    entries = (
        ("CompanyName", company_name),
        ("FileDescription", file_description),
        ("FileVersion", version),
        ("InternalName", original_filename),
        ("LegalCopyright", legal_copyright),
        ("OriginalFilename", original_filename),
        ("ProductName", product_name),
        ("ProductVersion", version),
    )
    string_nodes = []
    for k, v in entries:
        encoded = _utf16_nul(v)
        string_nodes.append(_encode_version_node(k, True, encoded, len(encoded) // 2))
    string_table = _encode_version_node("040904b0", True, b"", 0, string_nodes)
    string_file_info = _encode_version_node("StringFileInfo", True, b"", 0, (string_table,))
    translation = struct.pack("<HH", 0x0409, 0x04B0)
    var_node = _encode_version_node("Translation", False, translation, len(translation))
    var_file_info = _encode_version_node("VarFileInfo", True, b"", 0, (var_node,))
    version_info = _encode_version_node(
        "VS_VERSION_INFO", False, fixed, len(fixed), (string_file_info, var_file_info)
    )

    res = bytearray()
    # Mandatory 32-byte empty 32-bit .res header.
    res.extend(struct.pack("<IIHHHHIHHII", 0, 32, 0xFFFF, 0, 0xFFFF, 0, 0, 0, 0, 0, 0))
    # RT_VERSION (16), ID 1, en-US (0x0409), MOVEABLE | PURE (0x0030).
    res.extend(struct.pack("<IIHHHHIHHII", len(version_info), 32, 0xFFFF, 16, 0xFFFF, 1,
                           0, 0x0030, 0x0409, 0, 0))
    res.extend(version_info)
    _pad4(res)
    return bytes(res)


def write_windows_version_res(path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_windows_version_res(**kwargs))
    return path


def windows_shim_command(root, target, output_path, version_res=None):
    """Compile the zero-CRT Win32 launcher shim (`markitai-mcp.exe`)."""
    if target not in WINDOWS_TARGETS:
        raise ValueError("Windows launcher shim requires a supported Windows MSVC target")
    source = Path(root) / "scripts" / "win_shim" / "markitai_shim.rs"
    command = [
        "rustc",
        "--edition", "2024",
        "--crate-type", "bin",
        "--target", target,
        "-C", "opt-level=z",
        "-C", "panic=abort",
        "-C", "strip=symbols",
        "-C", "link-arg=/NODEFAULTLIB",
        "-C", "link-arg=/ENTRY:shim_entry",
        "-C", "link-arg=/SUBSYSTEM:CONSOLE",
        "-C", "link-arg=/OPT:REF",
        "-C", "link-arg=/OPT:ICF",
        "-C", "link-arg=/DEBUG:NONE",
    ]
    if version_res is not None:
        command.extend(["-C", f"link-arg={version_res}"])
    command.extend(["-o", str(output_path), str(source)])
    return command


def build_windows_shim(root, target, output_dir, environment):
    """Build and verify the ~4 KiB native Win32 launcher shim beside `markitai.exe`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shim = output_dir / "markitai-shim.exe"
    version_res = write_windows_version_res(
        output_dir / "markitai-mcp-version.res",
        version=_workspace_package_version(root),
        file_description="Markitai MCP Launcher",
        original_filename="markitai-mcp.exe",
    )
    result = subprocess.run(
        windows_shim_command(root, target, shim, version_res=version_res),
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError(f"Building Windows launcher shim failed (exit {result.returncode}):\n"
                           f"{result.stdout}{result.stderr}")
    verify_windows_cli_runtime(shim, target)
    return shim


def time_limits():
    """Minutes for all of a validation, one compiling stage and any other stage.

    The workflow's timeout for the lane is longer, to retain the evidence.
    """
    return 60, 30, 10


# A bundle's build and its installation and tests on the Intel Mac: tight, so
# that a lane that has slowed fails and is looked at.
BUNDLE_BUILD_MINUTES = 30
BUNDLE_TEST_MINUTES = 10
BUNDLE = "native-bundle.tar.gz"
VISION_READER = "markitai-vision-reader"
BUNDLE_PROGRAMS = ("markitai", "libmarkitai_ffi.dylib", "libmarkitai_node.dylib", VISION_READER)
MACOS_MINIMUM = "11.0"


def compile_dependencies_once(environment, macos):
    """Have the workspace build and maturin's wheel agree on each dependency's
    features and flags, as it otherwise compiles again for the wheel. On macOS maturin
    adds these flags to every crate's. The package tests run the programs so linked,
    and the release workflow links them strictly.
    """
    environment["CARGO_RESOLVER_FEATURE_UNIFICATION"] = "workspace"
    if macos:
        environment["CARGO_ENCODED_RUSTFLAGS"] += "\x1f" + "\x1f".join(
            ["-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"])


def release_overrides(environment):
    """The workflow's overrides of the release profile, for the evidence."""
    prefix = "CARGO_PROFILE_RELEASE_"
    return {key.removeprefix(prefix).lower(): value for key, value in sorted(environment.items())
            if key.startswith(prefix)}


def build_bundle(root, target, output):
    """Build on an arm64 Mac what an Intel Mac installs and tests with `--prebuilt`.

    An Intel runner is half as fast, so it builds nothing, as in the release
    workflow's `smoke-intel`. Nothing built here runs here.
    """
    environment = apply_path_remap(dict(os.environ, PYO3_PYTHON=sys.executable), root)
    apply_sqlite_trim_flags(environment)
    environment.setdefault("MACOSX_DEPLOYMENT_TARGET", MACOS_MINIMUM)
    compile_dependencies_once(environment, target.endswith("-apple-darwin"))
    deadline = time.monotonic() + BUNDLE_BUILD_MINUTES * 60
    wheels = output / "wheel"
    wheels.mkdir()
    steps = []

    def run(name, command, cwd):
        log = output / "logs" / f"{len(steps):02}-{name}.log"

        def progress(event, **fields):
            print(json.dumps({"stage": name, "event": event, **fields}, ensure_ascii=True), flush=True)

        started = time.monotonic()
        result = run_logged([str(value) for value in command], cwd=cwd, env=environment, log=log,
                            timeout=max(.1, deadline - time.monotonic()), progress=progress)
        duration = time.monotonic() - started
        progress("completed", duration_seconds=duration, exit_code=result.returncode)
        steps.append({"name": name, "exit_code": result.returncode, "duration_seconds": duration,
                      "log": str(log.relative_to(output))})
        if result.returncode:
            raise RuntimeError(f"{name} failed; inspect {log}")
        return log.read_text(encoding="utf-8", errors="replace")

    record = {"schema": 1, "target": target, "steps": steps, "status": "running",
              "release_overrides": release_overrides(environment),
              "macos_minimum": environment["MACOSX_DEPLOYMENT_TARGET"]}
    try:
        record["source_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, encoding="utf-8"
        ).strip()
        record["compiler"] = run("compiler", ["rustc", "-vV"], root)
        run("build", ["cargo", "build", "--workspace", "--release", "--locked",
                      "--features", "pyo3/extension-module", "--target", target], root)
        run("python-wheel", ["maturin", "build", "--release", "--locked", "--target", target, "--out", wheels,
                             "--interpreter", sys.executable], root / "bindings/python")
        built = list(wheels.glob("*.whl"))
        if len(built) != 1:
            raise RuntimeError(f"Expected one wheel, found {len(built)}")
        products = Path(environment.get("CARGO_TARGET_DIR", root / "target")) / target / "release"
        members = {f"release/{name}": products / name for name in BUNDLE_PROGRAMS}
        members[f"wheel/{built[0].name}"] = built[0]
        record["files"] = {name: identity(path) for name, path in members.items()}
        manifest = output / "manifest.json"
        manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        with tarfile.open(output / BUNDLE, "w:gz", compresslevel=1) as bundle:
            bundle.add(manifest, arcname="manifest.json")
            for name, path in members.items():
                bundle.add(path, arcname=name)
        shutil.rmtree(wheels)
        record["status"] = "passed"
    except Exception as error:
        record["status"] = "failed"
        record["error"] = str(error)
    (output / "evidence.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "evidence": str(output / "evidence.json")}))
    return 0 if record["status"] == "passed" else 1


def install_bundle(bundle, directory, release, host, revision):
    """Unpack a `build_bundle` for this host and this commit, with the bytes it
    recorded, into the directory a native build writes. Returns its manifest and wheel."""
    directory.mkdir()
    with tarfile.open(bundle) as archive:
        archive.extractall(directory, filter="data")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("target") != host:
        raise RuntimeError(f"The bundle is for {manifest.get('target')}, not {host}")
    if manifest.get("source_revision") != revision:
        raise RuntimeError(f"The bundle is of {manifest.get('source_revision')}, not {revision}")
    for name, expected in manifest["files"].items():
        if identity(directory / name) != expected:
            raise RuntimeError(f"The bundle's {name} differs from what its build recorded")
    wheels = list((directory / "wheel").glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one wheel in the bundle, found {len(wheels)}")
    release.mkdir(parents=True, exist_ok=True)
    for name in BUNDLE_PROGRAMS:
        shutil.copy2(directory / "release" / name, release / name)
    return manifest, wheels[0]


def pinned_maturin(pyproject):
    """The exact maturin version `bindings/python/pyproject.toml` builds with."""
    import re
    match = re.search(r'requires\s*=\s*\[\s*"maturin==([0-9][0-9.]*)"\s*\]', pyproject)
    if not match:
        raise RuntimeError("bindings/python/pyproject.toml must pin maturin exactly")
    return match.group(1)


def identity(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def write_cli_zip(binary, archive, licenses, windows, documentation=None, mcp=None):
    """The MCP entry is a directly executable name on every supported host."""
    payloads = _cli_payloads(licenses, documentation)
    mcp_source = binary if mcp is None else mcp
    inputs = [binary, mcp_source] if windows else [binary]
    for path in inputs:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise RuntimeError("CLI ZIP inputs must be regular non-symlink files")
    before = [identity(path) for path in inputs]
    extension = ".exe" if windows else ""
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(binary, "markitai" + extension)
        for name, content in payloads.items():
            bundle.writestr(name, content)
        if windows:
            # Either the tiny native Win32 launcher shim (forwarding verbatim
            # argv[0] to sibling markitai.exe) or a direct copy when mcp=None.
            bundle.write(mcp_source, "markitai-mcp.exe")
        else:
            alias = zipfile.ZipInfo("markitai-mcp")
            alias.create_system = 3
            alias.external_attr = (0o120777 << 16)
            bundle.writestr(alias, b"markitai")
    if before != [identity(path) for path in inputs]:
        raise RuntimeError("CLI executable bytes changed during ZIP packaging")


def extract_cli_zip(archive_path, destination, binary, licenses, windows, documentation=None, mcp=None):
    """Validate every member before creating a fresh extraction directory."""
    payloads = _cli_payloads(licenses, documentation)
    mcp_source = binary if mcp is None else mcp
    extension = ".exe" if windows else ""
    executable_names = {"markitai" + extension: binary}
    alias_name = "markitai-mcp" + extension
    expected = {*executable_names, alias_name, *payloads}
    with zipfile.ZipFile(archive_path) as bundle:
        members = bundle.infolist()
        if len(members) != len(expected) or {item.filename for item in members} != expected:
            raise RuntimeError("CLI ZIP inventory differs from the declared files")
        for item in members:
            kind = stat.S_IFMT(item.external_attr >> 16)
            if item.filename == alias_name and not windows:
                if kind != stat.S_IFLNK or bundle.read(item) != b"markitai":
                    raise RuntimeError("CLI ZIP MCP alias is not the declared relative symlink")
                continue
            if item.is_dir() or kind not in {0, stat.S_IFREG}:
                raise RuntimeError("CLI ZIP member is not a regular file")
            source = executable_names.get(item.filename)
            if item.filename == alias_name:
                source = mcp_source
            if source is None:
                content = payloads[item.filename]
                if item.file_size != len(content) or bundle.read(item) != content:
                    raise RuntimeError("CLI ZIP payload differs from source")
            else:
                expected_identity = identity(source)
                if item.file_size != expected_identity["bytes"]:
                    raise RuntimeError("CLI ZIP executable size differs from the frozen binary")
                digest = hashlib.sha256()
                with bundle.open(item) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                if {"bytes": item.file_size, "sha256": digest.hexdigest()} != expected_identity:
                    raise RuntimeError("CLI ZIP executable differs from the frozen binary")
        destination.mkdir(parents=True, exist_ok=False)
        for item in members:
            target = destination / item.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if item.filename == alias_name and not windows:
                target.symlink_to("markitai")
            else:
                with bundle.open(item) as incoming, target.open("xb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
                if item.filename in executable_names or item.filename == alias_name:
                    target.chmod(0o755)
        for name, source in executable_names.items():
            if identity(destination / name) != identity(source):
                raise RuntimeError("Extracted CLI executable differs from source")
        if identity(destination / alias_name) != identity(mcp_source):
            raise RuntimeError("Extracted MCP alias differs from source")
        for name, content in payloads.items():
            if (destination / name).read_bytes() != content:
                raise RuntimeError("Extracted CLI payload differs from source")
    alias_kind = "symlink" if not windows else ("launcher_shim" if mcp is not None and mcp != binary else "executable_copy")
    return {"archive": identity(archive_path),
            "executables": {name: identity(destination / name) for name in executable_names},
            "mcp_alias": {"kind": alias_kind, "target": "markitai" + extension,
                          "identity": identity(destination / alias_name)},
            "attribution": {name: identity(destination / name) for name in licenses},
            "documentation": {name: identity(destination / name) for name in (documentation or {})}}


def mcp_probe(launcher, cwd, environment, log, timeout=30):
    """Exercise the installed executable over real JSON-RPC stdin/stdout."""
    messages = queue.Queue()
    stderr = bytearray()
    process = subprocess.Popen([str(launcher)], cwd=cwd, env=environment,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def read_stdout():
        try:
            total = 0
            while line := process.stdout.readline(65537):
                total += len(line)
                if len(line) > 65536 or total > 1024 * 1024:
                    raise RuntimeError("MCP probe output exceeded its bound")
                messages.put(json.loads(line))
        except Exception as error:
            messages.put(error)
        finally:
            messages.put(None)

    def read_stderr():
        while block := process.stderr.read(8192):
            if len(stderr) < 1024 * 1024:
                stderr.extend(block[:1024 * 1024 - len(stderr)])

    tasks = [threading.Thread(target=read_stdout, daemon=True), threading.Thread(target=read_stderr, daemon=True)]
    for task in tasks:
        task.start()
    received = []

    def send(value):
        process.stdin.write(json.dumps(value).encode("utf-8") + b"\n")
        process.stdin.flush()

    def response(identifier):
        value = messages.get(timeout=timeout)
        if isinstance(value, Exception):
            raise value
        if not isinstance(value, dict) or value.get("jsonrpc") != "2.0" or value.get("id") != identifier or "error" in value:
            raise RuntimeError("MCP probe did not receive its successful JSON-RPC response")
        received.append(value)
        return value.get("result")

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "markitai-package-probe", "version": "1"}}})
        result = response(1)
        if not isinstance(result, dict) or result.get("protocolVersion") != "2025-11-25":
            raise RuntimeError("MCP initialize negotiated an unexpected protocol")
        send({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        result = response(2)
        tools = result.get("tools") if isinstance(result, dict) else None
        names = [item.get("name") for item in tools] if isinstance(tools, list) and all(isinstance(t, dict) for t in tools) else None
        if names != ["convert_document", "convert_url", "batch_convert", "job_status"]:
            raise RuntimeError("MCP installed tool inventory is incomplete or unexpected")
        process.stdin.close()
        if process.wait(timeout=timeout):
            raise RuntimeError("MCP installed executable failed after EOF")
        return {"ran": True, "command": [str(launcher)], "cwd": str(cwd),
                "protocol_version": "2025-11-25", "tools": names, "exit_code": process.returncode}
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        for task in tasks:
            task.join(timeout=5)
        for stream in [process.stdin, process.stdout, process.stderr]:
            stream.close()
        log.write_bytes(json.dumps({"responses": received, "exit_code": process.returncode},
                                   indent=2, ensure_ascii=False).encode("utf-8") + b"\n" + bytes(stderr))


def doctor_probe(binary, cwd, environment, log):
    """Record readiness separately from packaging; never install dependencies."""
    result = subprocess.run([str(binary), "doctor", "--json"], cwd=cwd, env=environment,
                            capture_output=True, timeout=120)
    log.write_bytes(result.stdout + b"\n" + result.stderr)
    checks = json.loads(result.stdout)
    statuses = {"ok", "warning", "missing", "error"}
    if (result.returncode not in {0, 1} or not isinstance(checks, dict) or not checks
            or any(not isinstance(check, dict) or check.get("status") not in statuses for check in checks.values())):
        raise RuntimeError("Installed doctor did not return a valid diagnostic report")
    return {"ran": True, "command": [str(binary), "doctor", "--json"], "cwd": str(cwd),
            "exit_code": result.returncode, "configuration_ready": result.returncode == 0,
            "checks": checks,
            "limitations": [] if result.returncode == 0 else ["The isolated configuration has unmet requirements; no repair/download was attempted."]}


def source_snapshot(root, paths):
    """Hash source bytes and symlink text, including already-dirty files."""
    files = {}
    for relative in sorted(set(paths)):
        path = root / relative
        if path.is_symlink():
            value = os.fsencode(os.readlink(path))
            if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
                raise RuntimeError(f"Source symlink is not an in-repository file: {relative}")
            files[relative] = {"kind": "symlink", "sha256": hashlib.sha256(value).hexdigest(),
                               "target": identity(path)}
        elif path.is_file():
            files[relative] = {"kind": "file", **identity(path),
                               "executable": bool(path.stat().st_mode & 0o111)}
        else:
            raise RuntimeError(f"Source file is missing or not a regular file: {relative}")
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "files": files}


def npm_command(npm, node, host_platform=sys.platform):
    """Avoid cmd.exe quoting and CreateProcess failures for npm.cmd on Windows."""
    if host_platform != "win32" or Path(npm).suffix.lower() not in {".cmd", ".bat"}:
        return [str(npm)]
    if not node:
        raise RuntimeError("node is required to invoke the Windows npm CLI")
    for directory in dict.fromkeys([Path(npm).parent, Path(node).parent]):
        cli = directory / "node_modules" / "npm" / "bin" / "npm-cli.js"
        if cli.is_file():
            return [str(node), str(cli)]
    raise RuntimeError("Cannot locate npm-cli.js beside npm.cmd or node; install a standard Node/npm distribution")


def packed_filename(stdout):
    """npm 11 prints `pack --json` as a list of packages; npm 12 as an object keyed by package name."""
    packed = json.loads(stdout)
    entries = list(packed.values()) if isinstance(packed, dict) else packed
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
        raise RuntimeError("npm pack --json did not describe exactly one package")
    filename = entries[0].get("filename")
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise RuntimeError("npm pack --json reported no plain package file name")
    return filename


def verify_node_licenses(package, licenses):
    with tarfile.open(package, "r:gz") as bundle:
        for name, expected in licenses.items():
            members = [entry for entry in bundle.getmembers() if entry.name == f"package/{name}"]
            if len(members) != 1 or not members[0].isfile():
                raise RuntimeError(f"Node package is missing regular {name}")
            if bundle.extractfile(members[0]).read() != expected:
                raise RuntimeError(f"Node package {name} differs from the source")


def stage_node_licenses(directory, licenses):
    """Preserve original evidence names despite npm's nested *.orig default."""
    overrides = {}
    for name, content in licenses.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        if target.suffix == ".orig":
            overrides.setdefault(target.parent, []).append("!" + target.name)
    for parent, entries in overrides.items():
        (parent / ".npmignore").write_text("\n".join(sorted(entries)) + "\n", encoding="utf-8")
    # npm propagates default exclusions through explicit nested file entries.
    # Listing their private staging directories lets the leaf override apply.
    return sorted(parent.relative_to(directory).as_posix() for parent in overrides)


def _sbom_without_local_paths(data, root, environ=None, home=None, windows=None):
    """A CycloneDX SBOM (maturin generates one through cargo-cyclonedx) with the
    `path+file://` locators of path dependencies made relative: the checkout
    becomes `.` (vendored crates stay `./vendor/...`), the registry and
    toolchain keep their crate-relative tail, and any other home path is
    stripped, so the wheel's SBOM names no build machine. maturin 1.9-1.15 has
    no option to disable or configure this SBOM, so it is rewritten here.

    Cargo writes these locators as file URLs: percent-escaped, and on Windows
    `file:///C:/Users/...` with forward slashes, so paths are compared in that
    form (case-insensitively on Windows). `environ`, `home` and `windows` default
    to this host; tests pass another host's."""
    import ntpath
    import posixpath
    import re
    from urllib.parse import quote, unquote

    environ = os.environ if environ is None else environ
    home = os.path.expanduser("~") if home is None else str(home)
    windows = os.name == "nt" if windows is None else windows
    join = ntpath.join if windows else posixpath.join
    cargo_home = environ.get("CARGO_HOME") or join(home, ".cargo")
    rustup_home = environ.get("RUSTUP_HOME") or join(home, ".rustup")

    def url_path(path):
        """`path` as the decoded path of the file URL Cargo writes for it."""
        text = str(path)
        if windows:
            text = "/" + text.replace("\\", "/")
        return text.rstrip("/")

    def fold(text):
        return text.casefold() if windows else text

    # The most specific first: the checkout and the toolchain may live under home.
    prefixes = [(url_path(root), ""), (url_path(cargo_home) + "/registry", "registry/"),
                (url_path(rustup_home), "rustup/"), (url_path(home), "")]

    def shorten(match):
        path = unquote(match.group(1))
        for base, name in prefixes:
            head, rest = path[:len(base)], path[len(base):]
            if fold(head) == fold(base) and rest[:1] in ("", "/"):
                relative = name + rest[1:]
                return "path+file://." + ("/" + quote(relative, safe="/:@!$&'()*+,;=") if relative else "")
        return match.group(0)

    return re.sub(r"path\+file://(/[^\"#\s]*)", shorten, data)


def check_vision_reader(installed, built, environment):
    """An installed reader is the one built, can be run, and goes when its stdin closes."""
    if identity(installed) != identity(built):
        raise RuntimeError(f"{installed} is not the reader built")
    done = subprocess.run([installed], stdin=subprocess.DEVNULL, capture_output=True, timeout=60, env=environment)
    if done.returncode != 0:
        raise RuntimeError(f"{installed} ended with {done.returncode}")


def supplement_wheel_licenses(source, destination, licenses, root=None, programs=None):
    """Keep the original wheel and record a separate, explicitly supplemented wheel.

    Native and Python bytes remain unchanged. This adds files to dist-info and
    rebuilds RECORD; it does not claim the project declares PEP 639 license-files.
    `programs` are executables to add, by their path in the wheel.
    """
    with zipfile.ZipFile(source) as original:
        names = original.namelist()
        if len(names) != len(set(names)):
            raise RuntimeError("Wheel contains duplicate paths")
        records = [name for name in names if name.endswith(".dist-info/RECORD")]
        if len(records) != 1:
            raise RuntimeError("Wheel must contain exactly one RECORD")
        record = records[0]
        if record + ".jws" in names or record + ".p7s" in names:
            raise RuntimeError("Refusing to change a signed wheel")
        directory = record.rsplit("/", 1)[0]
        additions = {f"{directory}/licenses/{name}": value for name, value in licenses.items()}
        rows = []
        with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as result:
            for info in original.infolist():
                if info.filename == record:
                    continue
                if info.filename in additions:
                    if original.read(info.filename) != additions.pop(info.filename):
                        raise RuntimeError(f"Wheel already has conflicting {info.filename}")
                is_sbom = root is not None and "/sboms/" in info.filename and info.filename.endswith(".json")
                if is_sbom:
                    cleaned = _sbom_without_local_paths(
                        original.read(info.filename).decode("utf-8"), root
                    ).encode("utf-8")
                    result.writestr(info, cleaned)
                    digest = hashlib.sha256(cleaned)
                    size = len(cleaned)
                else:
                    digest = hashlib.sha256()
                    size = 0
                    with original.open(info) as incoming, result.open(info, "w") as outgoing:
                        for block in iter(lambda: incoming.read(1024 * 1024), b""):
                            outgoing.write(block)
                            digest.update(block)
                            size += len(block)
                encoded = base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode("ascii")
                rows.append([info.filename, f"sha256={encoded}", str(size)])
            for name, value in additions.items():
                result.writestr(name, value)
                encoded = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b"=").decode("ascii")
                rows.append([name, f"sha256={encoded}", str(len(value))])
            for name, path in (programs or {}).items():
                if name in names:
                    raise RuntimeError(f"Wheel already has {name}")
                value = Path(path).read_bytes()
                entry = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.external_attr = (stat.S_IFREG | 0o755) << 16
                result.writestr(entry, value)
                encoded = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b"=").decode("ascii")
                rows.append([name, f"sha256={encoded}", str(len(value))])
            rows.append([record, "", ""])
            buffer = io.StringIO(newline="")
            csv.writer(buffer, lineterminator="\n").writerows(rows)
            result.writestr(record, buffer.getvalue().encode("utf-8"))
    return {"operation": "add_dist_info_licenses_and_rebuild_RECORD", "original": identity(source),
            "supplemented": identity(destination), "license_directory": directory + "/licenses"}


def package_attribution(root):
    """Attribution every package carries: the project's license and notice,
    pricing data, the Tailwind palette, portable engines and vendored
    upstream licenses."""
    licenses = {name: (root / name).read_bytes() for name in ["LICENSE", "NOTICE"]}
    licenses.update(pricing_files(root))
    licenses.update(tailwind_files(root))
    licenses.update(upstream_files(root))
    licenses.update(portable_files(root))
    return licenses


def cli_attribution(root, licenses):
    """The CLI archives' attribution: the package attribution and the
    licenses of the web libraries the CLI embeds."""
    cli_licenses = dict(licenses)
    for name in [
        "marked-LICENSE",
        "DOMPurify-LICENSE",
        "preact-LICENSE",
        "phosphor-LICENSE",
        "lobehub-icons-LICENSE",
        "KaTeX-LICENSE",
        "pele-LICENSE",
        "Inter-OFL.txt",
        "provenance.json",
    ]:
        relative = "vendor/web/" + name
        cli_licenses[relative] = (root / relative).read_bytes()
    return cli_licenses


def _cli_license_paths(licenses):
    from pathlib import PurePosixPath
    for name in licenses:
        path = PurePosixPath(name)
        if (not name or not path.parts or path.is_absolute() or path.as_posix() != name
                or any(part in {"", ".", ".."} for part in path.parts)
                or "\\" in name or "\0" in name or ":" in name or any(part.endswith((".", " ")) for part in path.parts)
                or path.parts[0].lower() in {"markitai", "markitai-mcp", "markitai.exe", "markitai-mcp.exe"}):
            raise RuntimeError("Unsafe CLI attribution path")


def _cli_payloads(licenses, documentation):
    _cli_license_paths(licenses)
    if documentation is not None:
        validate_documentation(documentation)
    payloads = dict(licenses)
    for name, content in (documentation or {}).items():
        if name in payloads:
            raise RuntimeError("CLI documentation collides with attribution")
        payloads[name] = content
    folded = set()
    for name, content in payloads.items():
        if not isinstance(content, bytes):
            raise RuntimeError("CLI payload must contain bytes")
        key = name.casefold()
        if key in folded:
            raise RuntimeError("CLI payload paths collide on a case-insensitive filesystem")
        folded.add(key)
    for key in folded:
        parts = key.split("/")
        if any("/".join(parts[:end]) in folded for end in range(1, len(parts))):
            raise RuntimeError("CLI payload file collides with another payload's parent directory")
    return payloads


def tar_compression_mode(path, action):
    """Map `.tar.gz`, `.tar.xz`, or `.tar.zst` to tarfile open mode (`r:*` or `x:*`)."""
    name = Path(path).name
    if name.endswith(".tar.gz"):
        return f"{action}:gz"
    if name.endswith(".tar.xz"):
        return f"{action}:xz"
    if name.endswith(".tar.zst"):
        return f"{action}:zst"
    raise RuntimeError(f"Unsupported Unix tar archive suffix: {name}")


def _open_tar(path, action):
    """Open `.tar.gz`, `.tar.xz`, or `.tar.zst` (using stdlib tarfile or zstd CLI fallback)."""
    import contextlib
    mode = tar_compression_mode(path, action)
    if mode.endswith(":zst"):
        try:
            return tarfile.open(path, mode)
        except tarfile.CompressionError:
            pass

        @contextlib.contextmanager
        def zst_cli():
            zstd = shutil.which("zstd")
            if not zstd:
                raise RuntimeError("zstd is required to handle .tar.zst on Python < 3.14")
            if action == "x":
                if Path(path).exists():
                    raise FileExistsError(path)
                buffer = io.BytesIO()
                with tarfile.open(fileobj=buffer, mode="w") as archive:
                    yield archive
                subprocess.run([zstd, "-19", "-q", "-o", str(path)], input=buffer.getvalue(), check=True)
            else:
                raw = subprocess.check_output([zstd, "-dc", str(path)])
                with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
                    yield archive

        return zst_cli()
    return tarfile.open(path, mode)


def write_single_binary_tar(binary, destination, licenses, documentation=None):
    """Unix delivery: one regular executable, relative aliases, exact attribution.

    Supports `.tar.gz`, `.tar.xz`, and `.tar.zst` based on `destination` suffix.
    """
    payloads = _cli_payloads(licenses, documentation)
    if binary.is_symlink() or not binary.is_file():
        raise RuntimeError("CLI delivery requires a regular executable")
    with _open_tar(destination, "x") as archive:
        member = tarfile.TarInfo("markitai")
        member.size = binary.stat().st_size
        member.mode = 0o755
        with binary.open("rb") as stream:
            archive.addfile(member, stream)
        for name in ["markitai-mcp"]:
            alias = tarfile.TarInfo(name)
            alias.type = tarfile.SYMTYPE
            alias.linkname = "markitai"
            alias.mode = 0o777
            archive.addfile(alias)
        for name, content in payloads.items():
            member = tarfile.TarInfo(name)
            member.mode = 0o644
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))


def extract_single_binary_tar(archive_path, destination, binary, licenses, documentation=None):
    """Validate the complete inventory before extracting our narrowly shaped tar."""
    payloads = _cli_payloads(licenses, documentation)
    with _open_tar(archive_path, "r") as archive:
        members = archive.getmembers()
        expected = {"markitai", "markitai-mcp", *payloads}
        if len(members) != len(expected) or {m.name for m in members} != expected:
            raise RuntimeError("Single-binary CLI archive has an unexpected member inventory")
        by_name = {member.name: member for member in members}
        executable = by_name["markitai"]
        if (not executable.isfile() or executable.size != binary.stat().st_size
                or executable.mode != 0o755):
            raise RuntimeError("Single-binary CLI archive has an invalid executable")
        for name in ["markitai-mcp"]:
            alias = by_name[name]
            if not alias.issym() or alias.linkname != "markitai":
                raise RuntimeError("CLI aliases must be relative symlinks to markitai")
        for name, content in payloads.items():
            member = by_name[name]
            if (not member.isfile() or member.mode != 0o644 or member.size != len(content)
                    or archive.extractfile(member).read() != content):
                raise RuntimeError("CLI payload is missing or differs from source")
        destination.mkdir(parents=True, exist_ok=False)
        target = destination / "markitai"
        with target.open("xb") as stream:
            shutil.copyfileobj(archive.extractfile(executable), stream)
        target.chmod(0o755)
        if identity(target) != identity(binary):
            raise RuntimeError("Archived CLI executable differs from the frozen binary")
        for name, content in payloads.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(content)
            if target.read_bytes() != content:
                raise RuntimeError("Extracted CLI payload differs from source")
        for name in ["markitai-mcp"]:
            (destination / name).symlink_to("markitai")
            if os.readlink(destination / name) != "markitai" or identity(destination / name) != identity(binary):
                raise RuntimeError("Extracted CLI alias does not address the frozen executable")
    return {"archive": identity(archive_path), "executable": identity(destination / "markitai"),
            "aliases": [{"path": name, "target": "markitai", "kind": "symlink"}
                        for name in ["markitai-mcp"]],
            "attribution": {name: identity(destination / name) for name in licenses},
            "documentation": {name: identity(destination / name) for name in (documentation or {})}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-host", help="Build (or take from --prebuilt), install and test for this host")
    parser.add_argument("--build-for", help="Only build a bundle for this other target")
    parser.add_argument("--prebuilt", type=Path, help="A bundle from --build-for to install and test instead of building")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.expected_host) == bool(args.build_for) or (args.prebuilt and args.build_for):
        parser.error("Give --expected-host, with or without --prebuilt, or --build-for")
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    if args.build_for:
        return build_bundle(root, args.build_for, output)
    prebuilt = args.prebuilt.resolve() if args.prebuilt else None
    local = root / ".local"
    local.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="ci-packages-", dir=local))
    state = work / "state"
    state.mkdir()
    isolated_home = work / "home"
    isolated_home.mkdir()
    (work / "tmp").mkdir()
    npm_config = work / "npmrc"
    npm_config.write_text("", encoding="utf-8")
    # Help assertions use English independently of a Windows runner's UI language.
    environment = dict(os.environ, MARKITAI_HOME=str(state), PYO3_PYTHON=sys.executable,
                       HOME=str(isolated_home), MARKITAI_LANG="en", TMPDIR=str(work / "tmp"),
                       TMP=str(work / "tmp"), TEMP=str(work / "tmp"),
                       npm_config_userconfig=str(npm_config), npm_config_update_notifier="false")
    environment.setdefault("CARGO_HOME", str(Path.home() / ".cargo"))
    environment.setdefault("RUSTUP_HOME", str(Path.home() / ".rustup"))
    # Every cargo build below (workspace, the static-CRT CLI, maturin's wheel)
    # inherits this, so none ships local build paths.
    apply_path_remap(environment, root)
    apply_sqlite_trim_flags(environment)
    compile_dependencies_once(environment, sys.platform == "darwin")
    for key in ["PYTHONPATH", "PYTHONHOME", "NODE_PATH", "NODE_OPTIONS"]:
        environment.pop(key, None)
    environment["MARKITAI_TEST_NUMBERS_FIXTURES"] = str(root / "crates/markitai-core/src/formats/numbers/fixtures")
    # This script tests native builds. A foreign Cargo target cannot be loaded
    # into the Python/Node processes running on this host.
    if environment.get("CARGO_BUILD_TARGET"):
        raise SystemExit("Unset CARGO_BUILD_TARGET for native package validation")
    target = Path(environment.get("CARGO_TARGET_DIR", root / "target"))
    if not target.is_absolute():
        target = root / target
    # The current Go source binding names this directory in its cgo directives.
    # Do not accidentally test a stale FFI from there after building elsewhere.
    if target.resolve() != (root / "target").resolve():
        raise SystemExit("Native package validation currently requires CARGO_TARGET_DIR=target for Go/cgo")
    release = target / "release"
    budget, compiling_limit, other_limit = (
        (BUNDLE_TEST_MINUTES, BUNDLE_TEST_MINUTES, BUNDLE_TEST_MINUTES) if prebuilt else time_limits())
    deadline = time.monotonic() + budget * 60
    record = {
        "schema": 1,
        "time_budget_seconds": budget * 60,
        "status": "running",
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "expected_host": args.expected_host,
        "python": sys.version,
        "work_directory": str(work),
        "steps": [],
        "artifacts": {},
        "release_overrides": release_overrides(os.environ),
        "limitations": ["No signing, publishing or other-host result is implied."],
    }
    if release_overrides(os.environ):
        record["limitations"].append("Not the shipped optimization: the release workflow builds and exercises that.")

    def git(*arguments):
        return subprocess.check_output(["git", *arguments], cwd=root, text=True, encoding="utf-8").strip()

    def snapshot():
        names = subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root)
        return source_snapshot(root, [os.fsdecode(name) for name in names.split(b"\0") if name])

    def run(name, command, cwd=root, env=None):
        command = [str(value) for value in command]
        log = output / "logs" / f"{len(record['steps']):02}-{name}.log"
        started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        started = time.monotonic()

        def progress(event, **fields):
            # Stage names are fixed by this script. Never echo commands,
            # environment values, child output or exception messages here.
            entry = {"stage": name, "event": event, **fields}
            line = json.dumps(entry, ensure_ascii=True)
            with (output / "stage-progress.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
                stream.flush()
            print(line, flush=True)

        progress("started", started_at=started_at)
        exit_code = None
        error_type = None
        try:
            # Compilers retain their optimization profile. Silence is not a hang:
            # link-time optimization can legitimately write no output for minutes.
            compiling = name in {"build", "build-cli-static-crt", "python-wheel"}
            limit = (compiling_limit if compiling else other_limit) * 60
            result = run_logged(command, cwd=cwd, env=env or environment, log=log,
                                timeout=min(limit, max(.1, deadline - time.monotonic())), progress=progress)
            exit_code = result.returncode
        except BaseException as error:
            error_type = type(error).__name__
            raise
        finally:
            completed_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
            duration = time.monotonic() - started
            step = {"name": name, "command": command, "cwd": str(cwd),
                    "exit_code": exit_code, "log": str(log.relative_to(output)),
                    "log_identity": identity(log) if log.exists() else None,
                    "started_at": started_at, "completed_at": completed_at,
                    "duration_seconds": duration}
            if error_type:
                step["error_type"] = error_type
            record["steps"].append(step)
            progress("completed", started_at=started_at, completed_at=completed_at,
                     duration_seconds=duration, exit_code=exit_code, error_type=error_type)
        if exit_code:
            raise RuntimeError(f"{name} failed; inspect {log}")
        return log.read_text(encoding="utf-8", errors="replace")

    def artifact(path):
        record["artifacts"][str(path.relative_to(output))] = identity(path)

    try:
        record["source_revision"] = git("rev-parse", "HEAD")
        record["source_status_before"] = git("status", "--porcelain")
        if record["source_status_before"]:
            raise RuntimeError("Package validation requires a clean source checkout")
        record["source_before"] = snapshot()
        licenses = package_attribution(root)
        compiler = run("compiler", ["rustc", "-vV"])
        record["compiler"] = compiler
        host = next(line.split(": ", 1)[1] for line in compiler.splitlines()
                    if line.startswith("host: "))
        if host != args.expected_host:
            raise RuntimeError(f"Expected {args.expected_host}, rustc reports {host}")
        # Windows extensions retain their normal CRT policy. Build standalone
        # CLIs separately so +crt-static cannot affect DLLs or proc-macros.
        # Only maturin's wheel is installed and accepted below. The workspace's
        # Python library and its feature are there for the dependencies they share.
        workspace_build = ["cargo", "build", "--workspace", "--release", "--locked",
                           "--features", "pyo3/extension-module"]
        if host in WINDOWS_TARGETS:
            workspace_build.extend(["--exclude", "markitai-cli"])
        if prebuilt:
            record["prebuilt"], prebuilt_wheel = install_bundle(
                prebuilt, work / "prebuilt", release, host, record["source_revision"])
        else:
            run("build", workspace_build)
        cli_release = release
        if host in WINDOWS_TARGETS:
            command, cli_environment, cli_release = windows_cli_build(root, host, environment)
            run("build-cli-static-crt", command, env=cli_environment)
            record["cli_build"] = {"target": host, "crt": "static", "release_directory": str(cli_release)}
        record["source_after_workspace_build"] = snapshot()
        if record["source_before"] != record["source_after_workspace_build"]:
            raise RuntimeError("Source bytes changed during the workspace build")
        extension = ".exe" if sys.platform == "win32" else ""
        binary = cli_release / ("markitai" + extension)
        record["cli_executable"] = {**identity(binary), **verify_target_executable(binary, host)}
        # Windows ZIP MCP launcher uses a tiny (~4 KiB) zero-CRT Win32 launcher shim
        # forwarding verbatim argv[0] to sibling markitai.exe instead of duplicating the binary.
        if host in WINDOWS_TARGETS:
            mcp_binary = build_windows_shim(root, host, cli_release, cli_environment)
            verify_target_executable(mcp_binary, host)
        else:
            mcp_binary = None
        version = run("version", [binary, "--version"]).strip().split()[-1]

        cli_licenses = cli_attribution(root, licenses)
        cli_docs = cli_documentation(root)
        archive = output / f"markitai-cli-v{version}-{host}.zip"
        write_cli_zip(binary, archive, cli_licenses, os.name == "nt", cli_docs, mcp=mcp_binary)
        artifact(archive)
        extracted = work / "CLI 安装 with spaces"
        record["cli_zip"] = extract_cli_zip(archive, extracted, binary, cli_licenses, os.name == "nt", cli_docs, mcp=mcp_binary)
        if os.name == "nt":
            record["windows_cli_runtime"] = {
                name: verify_windows_cli_runtime(extracted / name, host)
                for name in ["markitai.exe", "markitai-mcp.exe"]
            }
        launcher = extracted / ("markitai-mcp" + extension)
        help_text = run("zip-mcp-alias-help", [launcher, "--help"], cwd=extracted)
        if "mcp" not in help_text.lower() or "Commands:" in help_text:
            raise RuntimeError("Archived MCP executable did not select its own command")
        if os.name == "nt":
            alias_version = run("zip-mcp-alias-version", [launcher, "--version"], cwd=extracted).strip()
            if alias_version != f"markitai-mcp {version}":
                raise RuntimeError("Windows MCP executable did not report its own name and version")
        record["cli_mcp_alias"] = {**record["cli_zip"]["mcp_alias"], "executed": True}
        protocol_log = output / "logs" / "installed-mcp-protocol.log"
        record["cli_mcp_protocol"] = mcp_probe(launcher, extracted, environment, protocol_log)
        record["cli_mcp_protocol"]["log_identity"] = identity(protocol_log)
        if os.name != "nt":
            single = output / f"markitai-cli-v{version}-{host}-single-binary.tar.gz"
            write_single_binary_tar(binary, single, cli_licenses, cli_docs)
            artifact(single)
            unpacked = work / "single-binary-cli"
            record["single_binary_cli"] = extract_single_binary_tar(single, unpacked, binary, cli_licenses, cli_docs)
            help_text = run("single-binary-mcp-alias-help", [unpacked / "markitai-mcp", "--help"], cwd=unpacked)
            if "mcp" not in help_text.lower() or "Commands:" in help_text:
                raise RuntimeError("Single-binary MCP alias did not select the MCP subcommand")
            record["single_binary_cli"]["mcp_alias_executed"] = True
        source = work / "source.md"
        source.write_text("# Native package\n\nHello 世界.\n", encoding="utf-8")
        text = run("archived-cli", [extracted / ("markitai" + extension), source, "--pure"], cwd=work)
        if text != source.read_text(encoding="utf-8"):
            raise RuntimeError("Archived CLI changed plain Unicode content")
        doctor_log = output / "logs" / "installed-doctor.log"
        record["doctor"] = doctor_probe(extracted / ("markitai" + extension), work, environment, doctor_log)
        record["doctor"]["log_identity"] = identity(doctor_log)

        native = output / "native"
        native.mkdir()
        libraries = {
            "darwin": ("libmarkitai_ffi.dylib", "libmarkitai_node.dylib"),
            "linux": ("libmarkitai_ffi.so", "libmarkitai_node.so"),
            "win32": ("markitai_ffi.dll", "markitai_node.dll"),
        }[sys.platform]
        ffi = native / libraries[0]
        shutil.copy2(release / libraries[0], ffi)
        shutil.copy2(root / "bindings/c/markitai.h", native / "markitai.h")
        artifact(ffi)
        artifact(native / "markitai.h")
        # On macOS a library reads with Vision through this, beside it (docs/bindings.md).
        vision_reader = release / VISION_READER if sys.platform == "darwin" else None
        if vision_reader:
            shutil.copy2(vision_reader, native / VISION_READER)
            artifact(native / VISION_READER)
        for name, content in licenses.items():
            target = native / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            artifact(target)

        node_source = work / "node-package"
        node_source.mkdir()
        for name in ["index.cjs", "index.d.ts", "package.json"]:
            shutil.copy2(root / "bindings/node" / name, node_source / name)
        evidence_directories = stage_node_licenses(node_source, licenses)
        package_json = node_source / "package.json"
        package = json.loads(package_json.read_text(encoding="utf-8"))
        package["files"] = list(dict.fromkeys([*package.get("files", []), *licenses, *evidence_directories]))
        package_json.write_text(json.dumps(package, indent=2) + "\n", encoding="utf-8")
        record["node_staging"] = {"operation": "include_attribution_and_preserve_nested_orig_evidence", "package_json": identity(package_json)}
        shutil.copy2(release / libraries[1], node_source / "markitai.node")
        if vision_reader:
            shutil.copy2(vision_reader, node_source / VISION_READER)
        npm = shutil.which("npm")
        if not npm:
            raise RuntimeError("npm is required for native Node package validation")
        npm = npm_command(npm, shutil.which("node"))
        node_package = output / packed_filename(run("node-pack", [*npm, "pack", "--json", "--pack-destination", output],
                                                    cwd=node_source))
        verify_node_licenses(node_package, licenses)
        artifact(node_package)
        consumer = work / "node-consumer"
        consumer.mkdir()
        run("node-install", [*npm, "install", "--ignore-scripts", "--no-audit", "--no-fund",
                             "--package-lock=false", node_package], cwd=consumer)
        installed_node = consumer / "node_modules" / package["name"]
        for name in ["index.cjs", "index.d.ts", "markitai.node", *licenses]:
            if identity(installed_node / name) != identity(node_source / name):
                raise RuntimeError(f"Installed Node package {name} differs from packed source")
        if vision_reader:
            check_vision_reader(installed_node / VISION_READER, vision_reader, environment)
        record["installed_node_native"] = identity(installed_node / "markitai.node")
        tests = (root / "bindings/node/test.cjs").read_text(encoding="utf-8")
        if tests.count("require('./index.cjs')") != 1:
            raise RuntimeError("Node test entrypoint changed; update the installed-package harness")
        (consumer / "test.cjs").write_text(tests.replace("require('./index.cjs')", "require('markitai')"), encoding="utf-8")
        run("installed-node-tests", ["node", "--test", "test.cjs"], cwd=consumer)

        wheels = output / "python"
        wheels.mkdir()
        raw_wheels = wheels / "original"
        raw_wheels.mkdir()
        if prebuilt:
            shutil.copy2(prebuilt_wheel, raw_wheels / prebuilt_wheel.name)
        else:
            pinned = pinned_maturin((root / "bindings/python/pyproject.toml").read_text(encoding="utf-8"))
            maturin = shutil.which("maturin")
            if not maturin:
                raise RuntimeError(f"Install maturin=={pinned} before package validation")
            found = run("maturin-version", [maturin, "--version"]).split()
            if found[-1:] != [pinned]:
                raise RuntimeError(f"The release wheel is built with maturin {pinned}, not {' '.join(found)}")
            run("python-wheel", [maturin, "build", "--release", "--locked", "--out", raw_wheels,
                                 "--interpreter", sys.executable], cwd=root / "bindings/python")
        record["source_after_wheel_build"] = snapshot()
        if record["source_before"] != record["source_after_wheel_build"]:
            raise RuntimeError("Source bytes changed during the wheel build")
        built = list(raw_wheels.glob("*.whl"))
        if len(built) != 1:
            raise RuntimeError("Expected exactly one native wheel")
        artifact(built[0])
        wheel = wheels / built[0].name
        record["wheel_supplement"] = supplement_wheel_licenses(
            built[0], wheel, cli_licenses, root,
            programs={f"markitai/{VISION_READER}": vision_reader} if vision_reader else None)
        artifact(wheel)
        venv = work / "python-env"
        run("python-environment", [sys.executable, "-m", "venv", venv])
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run("python-install", [python, "-m", "pip", "install", "--no-index", "--no-deps", wheel])
        if vision_reader:
            package = run("python-package-directory",
                          [python, "-c", "import markitai, os; print(os.path.dirname(markitai.__file__))"], cwd=work)
            check_vision_reader(Path(package.strip()) / VISION_READER, vision_reader, environment)
        # The commands Python markitai installed run the wheel's program.
        scripts = venv / ("Scripts" if os.name == "nt" else "bin")
        for name in ["markitai", "markitai-mcp"]:
            command = scripts / (name + (".exe" if os.name == "nt" else ""))
            reported = run(f"python-command-{name}", [command, "--version"], cwd=work).strip()
            if reported.split()[-1:] != [version]:
                raise RuntimeError(f"The wheel's {name} reported a different version")
        python_probe = """import hashlib, importlib.metadata, json, pathlib, sys, markitai
from markitai import _native
distribution = importlib.metadata.distribution('markitai')
files = {}
for item in distribution.files:
    if '.dist-info/licenses/' in str(item):
        path = pathlib.Path(distribution.locate_file(item))
        key = str(item).split('.dist-info/licenses/', 1)[1]
        files[key] = {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
native = pathlib.Path(_native.__file__)
print(json.dumps({'module': markitai.__file__, 'prefix': sys.prefix, 'licenses': files,
    'native': {'file': native.name, 'bytes': native.stat().st_size, 'sha256': hashlib.sha256(native.read_bytes()).hexdigest()}}))
"""
        installed_python = json.loads(run("installed-python-provenance", [python, "-c", python_probe], cwd=work))
        if not Path(installed_python["module"]).resolve().is_relative_to(venv.resolve()):
            raise RuntimeError("Python imported markitai outside the installed environment")
        for name in cli_licenses:
            if installed_python["licenses"].get(name) != identity(root / name):
                raise RuntimeError(f"Installed wheel {name} differs from the source")
        with zipfile.ZipFile(wheel) as bundle:
            native_names = [name for name in bundle.namelist()
                            if name == "markitai/" + installed_python["native"]["file"]]
            if len(native_names) != 1:
                raise RuntimeError("Installed Python native extension is not present in the wheel")
            native_bytes = bundle.read(native_names[0])
        if (installed_python["native"]["sha256"] != hashlib.sha256(native_bytes).hexdigest()
                or installed_python["native"]["bytes"] != len(native_bytes)):
            raise RuntimeError("Installed Python extension differs from its wheel")
        record["installed_python"] = installed_python
        run("installed-python-tests", [python, "-m", "unittest", "discover", "-s",
                                       root / "bindings/python/tests", "-v"], cwd=work)

        if os.name == "nt":
            record["limitations"].append("Windows Go/cgo import-library distribution is not validated by this job.")
            record["go"] = "not_run_windows_cgo_distribution_pending"
        else:
            run("go-tests", ["go", "test", "-race", "./..."], cwd=root / "bindings/go")
            record["go"] = "source_package_race_tests_passed"
        metadata = json.loads(run("cargo-metadata", ["cargo", "metadata", "--quiet", "--locked", "--format-version", "1"]))
        licenses = [{key: package.get(key) for key in ["name", "version", "license", "license_file", "source"]}
                    for package in metadata["packages"]]
        inventory = output / "dependency-licenses.json"
        inventory.write_text(json.dumps(licenses, indent=2) + "\n", encoding="utf-8")
        artifact(inventory)
        record["limitations"].append("Dependency license metadata is an inventory, not a completed redistribution review.")
        record["source_status_after"] = git("status", "--porcelain")
        record["source_after"] = snapshot()
        if (record["source_revision"] != git("rev-parse", "HEAD")
                or record["source_status_before"] != record["source_status_after"]
                or record["source_before"] != record["source_after"]):
            raise RuntimeError("Repository state changed during package validation")
        record["status"] = "passed"
    except Exception as error:
        record["status"] = "failed"
        record["error"] = str(error)
    finally:
        if "source_before" in record and "source_after" not in record:
            try:
                record["source_after"] = snapshot()
                record["source_status_after"] = git("status", "--porcelain")
                record["source_revision_after"] = git("rev-parse", "HEAD")
                record["source_changed"] = (record["source_before"] != record["source_after"]
                    or record["source_status_after"] != record["source_status_before"]
                    or record["source_revision_after"] != record["source_revision"])
            except Exception as error:
                record["source_after_error"] = str(error)
        record["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        (output / "evidence.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        write_summary(record, summary)
    print(json.dumps({"status": record["status"], "evidence": str(output / "evidence.json")}))
    return 0 if record["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
