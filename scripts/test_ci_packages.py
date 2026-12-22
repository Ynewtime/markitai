"""Counterexamples for package validation; one offline npm pack, no installation."""
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import warnings
from unittest.mock import patch
import subprocess
import tarfile
import tempfile
import unittest
import pathlib
import zipfile

from ci_packages import (apply_path_remap, apply_sqlite_trim_flags, _sbom_without_local_paths, npm_command,
                         packed_filename, source_snapshot, stage_node_licenses, supplement_wheel_licenses,
                         verify_node_licenses, write_cli_zip, extract_cli_zip, doctor_probe, mcp_probe, identity, package_attribution,
                         write_single_binary_tar, extract_single_binary_tar, windows_cli_build, time_limits, main, pinned_maturin,
                         install_bundle, BUNDLE, BUNDLE_BUILD_MINUTES, BUNDLE_PROGRAMS, BUNDLE_TEST_MINUTES,
                         apply_target_flags, MACOS_ARM64, NO_MACHINE_OUTLINER, SQLITE_TRIM_FLAGS)
from cli_documentation import DOCUMENTATION_PATHS
import bounded_run


def expected_remap(home, root):
    """The `--remap-path-prefix` rules `apply_path_remap` appends for a build
    whose home (and so CARGO_HOME and RUSTUP_HOME) is `home`."""
    prefix = lambda path: str(path).rstrip("/") + "/"
    return [f"--remap-path-prefix={prefix(home)}=",
            f"--remap-path-prefix={prefix(root)}=",
            f"--remap-path-prefix={prefix(home / '.rustup')}=rustup/",
            f"--remap-path-prefix={prefix(home / '.cargo' / 'registry')}=registry/"]


class PackageValidationTests(unittest.TestCase):
    def setUp(self):
        bounded_run.watch(self)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)


    def test_windows_cli_crt_flags_preserve_cargo_precedence_without_changing_bindings(self):
        for target in ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"]:
            target_key = "CARGO_TARGET_" + target.upper().replace("-", "_") + "_RUSTFLAGS"
            cases = [
                ({}, []),
                ({"RUSTFLAGS": "-C debuginfo=1  -Ctarget-feature=-crt-static"},
                 ["-C", "debuginfo=1", "-Ctarget-feature=-crt-static"]),
                ({"RUSTFLAGS": "ignored", "CARGO_ENCODED_RUSTFLAGS": "--cfg\x1ffeature=\"with spaces\""},
                 ["--cfg", 'feature="with spaces"']),
                ({"RUSTFLAGS": "ignored", "CARGO_ENCODED_RUSTFLAGS": ""}, []),
                ({target_key: "-C debuginfo=1", "CARGO_BUILD_RUSTFLAGS": "ignored"}, ["-C", "debuginfo=1"]),
                ({"CARGO_BUILD_RUSTFLAGS": "-C debuginfo=1"}, ["-C", "debuginfo=1"]),
            ]
            for overrides, expected in cases:
                with self.subTest(target=target, overrides=overrides):
                    original = {"HOME": str(self.root), "CARGO_BUILD_TARGET": "foreign", **overrides}
                    before = original.copy()
                    command, child, release = windows_cli_build(self.root, target, original)
                    self.assertEqual(original, before)
                    self.assertIsNot(child, original)
                    self.assertEqual(child["CARGO_ENCODED_RUSTFLAGS"].split("\x1f"),
                                     [*expected, "-Ctarget-feature=+crt-static"])
                    self.assertNotIn("RUSTFLAGS", child)
                    self.assertNotIn("CARGO_BUILD_TARGET", child)
                    self.assertEqual(command[command.index("--target") + 1], target)
                    self.assertEqual(command[command.index("--target-dir") + 1], child["CARGO_TARGET_DIR"])
                    self.assertEqual(release, self.root / "target/cli-static-crt" / target / "release")
                    self.assertNotIn("--bins", command)
                    self.assertEqual(command[command.index("--bin") + 1], "markitai")
                    self.assertEqual(command[command.index("-p") + 1], "markitai-cli")

    def test_a_lane_outlasts_its_budget_to_retain_the_evidence(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/native.yml").read_text(encoding="utf-8")

        def timeout(job):
            return int(re.search(rf"^  {job}:\n(?:(?!^  \S).*\n)*?    timeout-minutes: (\d+)$", workflow, re.M).group(1))

        budget, compiling, other = time_limits()
        self.assertGreater(timeout("native"), budget)
        self.assertGreater(budget, compiling)
        self.assertGreater(compiling, other)
        self.assertGreater(timeout("intel-bundle"), BUNDLE_BUILD_MINUTES)
        self.assertGreater(timeout("intel-packages"), BUNDLE_TEST_MINUTES)

    def bundle(self, *, target="x86_64-apple-darwin", revision="authored-source-revision", changed=None):
        """A bundle as `--build-for` writes it, of synthetic bytes."""
        source = self.root / "bundle-source"
        (source / "release").mkdir(parents=True)
        (source / "wheel").mkdir()
        members = {f"release/{name}": f"bytes of {name}".encode() for name in BUNDLE_PROGRAMS}
        members["wheel/markitai-1-cp310-abi3-macosx_11_0_x86_64.whl"] = b"wheel bytes"
        files = {}
        for name, content in members.items():
            (source / name).write_bytes(content)
            (source / name).chmod(0o755)
            files[name] = identity(source / name)
        (source / "manifest.json").write_text(json.dumps(
            {"target": target, "source_revision": revision, "files": files}), encoding="utf-8")
        if changed:
            (source / changed).write_bytes(b"other bytes")
        path = self.root / BUNDLE
        with tarfile.open(path, "w:gz") as archive:
            for name in ["manifest.json", *members]:
                archive.add(source / name, arcname=name)
        return path

    def test_a_bundle_lands_where_a_native_build_writes_and_stays_executable(self):
        release = self.root / "target/release"
        manifest, wheel = install_bundle(self.bundle(), self.root / "unpacked", release,
                                         "x86_64-apple-darwin", "authored-source-revision")
        self.assertEqual(manifest["target"], "x86_64-apple-darwin")
        self.assertEqual(wheel.read_bytes(), b"wheel bytes")
        for name in BUNDLE_PROGRAMS:
            self.assertEqual((release / name).read_bytes(), f"bytes of {name}".encode())
            if os.name == "posix":
                self.assertTrue((release / name).stat().st_mode & 0o100, name)

    def test_a_bundle_of_another_target_commit_or_bytes_is_refused(self):
        host, revision = "x86_64-apple-darwin", "authored-source-revision"
        for arguments, message in (({"target": "aarch64-apple-darwin"}, "aarch64-apple-darwin"),
                                   ({"revision": "another-revision"}, "another-revision"),
                                   ({"changed": "release/markitai"}, "release/markitai")):
            with self.subTest(arguments), self.assertRaisesRegex(RuntimeError, message):
                install_bundle(self.bundle(**arguments), self.root / "unpacked", self.root / "release", host, revision)
            shutil.rmtree(self.root / "bundle-source")
            shutil.rmtree(self.root / "unpacked")

    def test_building_a_bundle_cross_compiles_and_records_what_it_holds(self):
        output = self.root / "bundle-output"
        target = "x86_64-apple-darwin"
        root = Path(__file__).resolve().parents[1]
        products = self.root / "cargo-target"
        calls = []
        environments = []

        def run(command, **kwargs):
            calls.append(command)
            environments.append(kwargs["env"])
            if command[0] == "cargo":
                (products / target / "release").mkdir(parents=True)
                for name in BUNDLE_PROGRAMS:
                    (products / target / "release" / name).write_bytes(name.encode())
            if command[0] == "maturin":
                Path(command[command.index("--out") + 1], "m-1-cp310-abi3-macosx_11_0_x86_64.whl").write_bytes(b"wheel")
            kwargs["log"].write_bytes(b"")
            return subprocess.CompletedProcess(command, 0)

        with (patch("ci_packages.sys.argv", ["ci_packages.py", "--build-for", target, "--output", str(output)]),
              patch.dict(os.environ, {"HOME": str(self.root), "USERPROFILE": str(self.root), "CARGO_TARGET_DIR": str(products),
                                      "CARGO_PROFILE_RELEASE_LTO": "off"}, clear=True),
              patch("ci_packages.subprocess.check_output", return_value="authored-source-revision\n"),
              patch("ci_packages.run_logged", side_effect=run),
              patch("ci_packages.print")):
            self.assertEqual(main(), 0)
        cargo = next(command for command in calls if command[0] == "cargo")
        maturin = next(command for command in calls if command[0] == "maturin")
        self.assertEqual(cargo[cargo.index("--target") + 1], target)
        self.assertEqual(maturin[maturin.index("--target") + 1], target)
        # The wheel's features and maturin's flags in both, so that dependencies compile once.
        self.assertEqual(cargo[cargo.index("--features") + 1], "pyo3/extension-module")
        self.assertNotIn("--exclude", cargo)
        self.assertEqual(environments[1], environments[2])
        self.assertEqual(environments[1]["CARGO_RESOLVER_FEATURE_UNIFICATION"], "workspace")
        self.assertEqual(environments[1]["LIBSQLITE3_FLAGS"].split(), list(SQLITE_TRIM_FLAGS))
        self.assertEqual(environments[1]["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")[-4:],
                         ["-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"])
        release = self.root / "installed/release"
        manifest, wheel = install_bundle(output / BUNDLE, self.root / "installed-unpacked", release, target,
                                         "authored-source-revision")
        self.assertEqual(manifest["release_overrides"], {"lto": "off"})
        self.assertEqual(manifest["macos_minimum"], "11.0")
        self.assertEqual(wheel.read_bytes(), b"wheel")
        self.assertEqual({path.name for path in release.iterdir()}, set(BUNDLE_PROGRAMS))
        self.assertEqual(json.loads((output / "evidence.json").read_text())["status"], "passed")

    def test_with_a_bundle_nothing_is_compiled_on_the_intel_mac(self):
        host = "x86_64-apple-darwin"
        output = self.root / "native-output"
        calls = []

        def check_output(command, **kwargs):
            if command[1] == "ls-files":
                return b""
            return "" if command[1] == "status" else "authored-source-revision"

        def run(command, **kwargs):
            calls.append(command)
            kwargs["log"].write_text(f"host: {host}\n" if command[0] == "rustc" else "")
            return subprocess.CompletedProcess(command, 0)

        bundle = self.bundle()
        with (patch("ci_packages.sys.argv", ["ci_packages.py", "--expected-host", host, "--prebuilt", str(bundle),
                                             "--output", str(output)]),
              patch("ci_packages.__file__", str(self.root / "scripts/ci_packages.py")),
              patch("ci_packages.sys.platform", "darwin"),
              patch.dict(os.environ, {"HOME": str(self.root), "USERPROFILE": str(self.root)}, clear=True),
              patch("ci_packages.subprocess.check_output", side_effect=check_output),
              patch("ci_packages.run_logged", side_effect=run),
              patch("ci_packages.package_attribution", return_value={}),
              patch("ci_packages.platform.platform", return_value="test-platform"),
              patch("ci_packages.print"),
              patch("ci_packages.verify_target_executable", side_effect=RuntimeError("stop before execution"))):
            self.assertEqual(main(), 1)
        self.assertEqual([command[0] for command in calls], ["rustc"])
        record = json.loads((output / "evidence.json").read_text())
        self.assertEqual(record["error"], "stop before execution")
        self.assertEqual(record["prebuilt"]["target"], host)
        self.assertEqual((self.root / "target/release/markitai").read_bytes(), b"bytes of markitai")

    def test_the_wheel_and_ci_pin_one_exact_maturin(self):
        root = Path(__file__).resolve().parents[1]
        pinned = pinned_maturin((root / "bindings/python/pyproject.toml").read_text(encoding="utf-8"))
        workflow = (root / ".github/workflows/native.yml").read_text(encoding="utf-8")
        self.assertIn(f'pip install "maturin=={pinned}"', workflow)
        with self.assertRaises(RuntimeError):
            pinned_maturin('requires = ["maturin>=1.9,<2"]')

    def test_path_remap_appends_to_flags_and_covers_the_build_tree(self):
        root = self.root / "checkout"
        environ = {
            "CARGO_HOME": str(self.root / "cargo"),
            "RUSTUP_HOME": str(self.root / "rustup"),
            "CARGO_ENCODED_RUSTFLAGS": "-Clink-arg=-fuse-ld=lld",
        }
        result = apply_path_remap(dict(environ), root)
        flags = result["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
        # The existing (config-derived) flag is kept, remap rules appended.
        self.assertEqual(flags[0], "-Clink-arg=-fuse-ld=lld")
        self.assertNotIn("RUSTFLAGS", result)
        # Native paths with a `/` end: rustc compares path components, so it also
        # matches `C:\...\registry/` on Windows. The most specific rule is last.
        self.assertEqual(flags[1:], [f"--remap-path-prefix={Path.home()}/=",
                                     f"--remap-path-prefix={root}/=",
                                     f"--remap-path-prefix={self.root / 'rustup'}/=rustup/",
                                     f"--remap-path-prefix={self.root / 'cargo' / 'registry'}/=registry/"])

    def test_only_arm64_macos_builds_keep_the_machine_outliner_off(self):
        remapped = "--remap-path-prefix=/checkout/="
        for target in ["x86_64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"]:
            environment = {"CARGO_ENCODED_RUSTFLAGS": remapped}
            self.assertEqual(apply_target_flags(environment, target), {"CARGO_ENCODED_RUSTFLAGS": remapped}, target)
        environment = apply_target_flags({"CARGO_ENCODED_RUSTFLAGS": f"-Cdebuginfo=1\x1f{remapped}"}, MACOS_ARM64)
        self.assertEqual(environment["CARGO_ENCODED_RUSTFLAGS"].split("\x1f"),
                         ["-Cdebuginfo=1", remapped, NO_MACHINE_OUTLINER])
        # Once: a second build from the same environment adds nothing.
        self.assertEqual(apply_target_flags(dict(environment), MACOS_ARM64), environment)
        self.assertEqual(apply_target_flags({}, MACOS_ARM64), {"CARGO_ENCODED_RUSTFLAGS": NO_MACHINE_OUTLINER})
        self.assertEqual(NO_MACHINE_OUTLINER, "-Cllvm-args=--enable-machine-outliner=never")

    def test_sqlite_trim_flags_preserve_caller_flags_and_stay_idempotent(self):
        env = apply_sqlite_trim_flags({})
        flags = env["LIBSQLITE3_FLAGS"].split()
        self.assertEqual(flags, list(SQLITE_TRIM_FLAGS))
        # Every token uses -D/-U syntax required by libsqlite3-sys's build.rs (cc translates for MSVC).
        self.assertTrue(all(flag.startswith(("-D", "-U")) for flag in flags))
        self.assertIn("-DSQLITE_OMIT_LOAD_EXTENSION", flags)
        self.assertIn("-USQLITE_ENABLE_FTS5", flags)
        # Idempotent on repeated calls and preserves existing caller flags first.
        self.assertEqual(apply_sqlite_trim_flags(dict(env)), env)
        custom = apply_sqlite_trim_flags({"LIBSQLITE3_FLAGS": "-DSQLITE_MAX_EXPR_DEPTH=200 -USQLITE_ENABLE_FTS5"})
        self.assertEqual(custom["LIBSQLITE3_FLAGS"].split()[0], "-DSQLITE_MAX_EXPR_DEPTH=200")
        self.assertEqual(custom["LIBSQLITE3_FLAGS"].split().count("-USQLITE_ENABLE_FTS5"), 1)

    def test_sbom_loses_every_local_path(self):
        # Synthetic build users the repository privacy check accepts. Cargo writes path
        # dependencies as file URLs: percent-escaped, and `file:///C:/...` on Windows.
        for windows, root, home, environ, url, checkout in [
            (False, "/home/ci/checkout", "/home/ci", {"CARGO_HOME": "/opt/cargo"}, "/home/ci", "/home/ci/checkout"),
            (True, "C:\\Users\\ci\\checkout", "C:\\Users\\ci", {}, "/C:/Users/ci", "/C:/Users/ci/checkout"),
            (True, "C:\\Users\\a b\\checkout", "C:\\Users\\a b", {}, "/c:/users/A%20B", "/C:/Users/a%20b/checkout"),
            (True, "D:\\a\\checkout", "E:\\用户\\测试", {"RUSTUP_HOME": "D:\\rustup"},
             "/E:/%E7%94%A8%E6%88%B7/%E6%B5%8B%E8%AF%95", "/d:/a/checkout"),
        ]:
            with self.subTest(root=root):
                registry = (environ["CARGO_HOME"] if environ.get("CARGO_HOME") else url + "/.cargo") + "/registry"
                rustup = "/D:/rustup" if environ.get("RUSTUP_HOME") else url + "/.rustup"
                data = json.dumps({"components": [
                    {"bom-ref": f"path+file://{checkout}/crates/x#1"},
                    {"purl": f"path+file://{checkout}/vendor/lopdf#2"},
                    {"a": f"path+file://{registry}/src/idx/dep-1.0"},
                    {"b": f"path+file://{rustup}/toolchains/stable"},
                    {"c": f"path+file://{url}/elsewhere/y"},
                    {"keep": "pkg:cargo/serde@1.0"},
                ]})
                cleaned = _sbom_without_local_paths(data, root, environ=environ, home=home, windows=windows)
                self.assertEqual(json.loads(cleaned), {"components": [
                    {"bom-ref": "path+file://./crates/x#1"},
                    {"purl": "path+file://./vendor/lopdf#2"},
                    {"a": "path+file://./registry/src/idx/dep-1.0"},
                    {"b": "path+file://./rustup/toolchains/stable"},
                    {"c": "path+file://./elsewhere/y"},
                    {"keep": "pkg:cargo/serde@1.0"},
                ]})
        # A path outside the checkout, home and toolchains is not a build-machine path.
        self.assertEqual(_sbom_without_local_paths('"path+file:///D:/other/x#1"', "C:\\w", environ={},
                                                   home="C:\\Users\\ci", windows=True), '"path+file:///D:/other/x#1"')
        # This host's own file URL for its checkout, as Cargo writes it.
        root = self.root / "check out"
        data = json.dumps({"bom-ref": "path+" + (root / "crates" / "x").as_uri() + "#1"})
        self.assertEqual(json.loads(_sbom_without_local_paths(data, root)), {"bom-ref": "path+file://./crates/x#1"})

    def test_windows_cli_target_directory_keeps_custom_cache_separate(self):
        for cache in ["relative cache", str(self.root / "absolute cache")]:
            command, child, release = windows_cli_build(
                self.root, "aarch64-pc-windows-msvc", {"CARGO_TARGET_DIR": cache})
            base = Path(cache) if Path(cache).is_absolute() else self.root / cache
            self.assertEqual(release, base / "cli-static-crt/aarch64-pc-windows-msvc/release")
            self.assertEqual(child["CARGO_TARGET_DIR"], str(base / "cli-static-crt"))
        with self.assertRaisesRegex(ValueError, "Windows MSVC"):
            windows_cli_build(self.root, "x86_64-unknown-linux-gnu", {})

    def test_native_packaging_builds_bindings_with_original_flags_and_packages_static_cli(self):
        host = "x86_64-pc-windows-msvc"
        output = self.root / "native-output"
        calls = []
        root = Path(__file__).resolve().parents[1]

        def check_output(command, **kwargs):
            if command[1] == "ls-files":
                return b""
            return "" if command[1] == "status" else "authored-source-revision"

        def run(command, **kwargs):
            calls.append((command, kwargs["env"].copy()))
            if command[0] == "rustc":
                kwargs["log"].write_text(f"host: {host}\n")
            else:
                kwargs["log"].write_bytes(b"")
            return subprocess.CompletedProcess(command, 0)

        def work(**kwargs):
            # The checkout is the real one here, so its `.local` would keep a directory per run.
            (self.root / "work").mkdir()
            return str(self.root / "work")

        # Stop at the first executable inspection: no compiler, executable or
        # binding installer is actually run by this routing regression.
        with (patch("ci_packages.sys.argv", ["ci_packages.py", "--expected-host", host, "--output", str(output)]),
              patch("ci_packages.sys.platform", "win32"),
              patch.dict(os.environ, {"HOME": str(self.root), "USERPROFILE": str(self.root), "RUSTFLAGS": "-Cdebuginfo=1"}, clear=True),
              patch("ci_packages.tempfile.mkdtemp", side_effect=work),
              patch("ci_packages.subprocess.check_output", side_effect=check_output),
              patch("ci_packages.run_logged", side_effect=run),
              patch("ci_packages.package_attribution", return_value={}),
              patch("ci_packages.identity", return_value={}),
              patch("ci_packages.print"),
              patch("ci_packages.verify_target_executable", side_effect=RuntimeError("stop before execution")) as verify):
            self.assertEqual(main(), 1)
        builds = [(command, env) for command, env in calls if command[0] == "cargo"]
        self.assertEqual(len(builds), 2)
        binding_command, binding_environment = builds[0]
        self.assertEqual(binding_command[-4:], ["--features", "pyo3/extension-module", "--exclude", "markitai-cli"])
        self.assertEqual(binding_environment["CARGO_RESOLVER_FEATURE_UNIFICATION"], "workspace")
        # The original flags come first, then the rules that keep build paths
        # out of shipped files; RUSTFLAGS moves into the encoded form.
        remap = expected_remap(self.root, root)
        self.assertNotIn("RUSTFLAGS", binding_environment)
        self.assertEqual(binding_environment["CARGO_ENCODED_RUSTFLAGS"].split("\x1f"),
                         ["-Cdebuginfo=1", *remap])
        cli_command, cli_environment = builds[1]
        self.assertEqual(cli_command[cli_command.index("--target") + 1], host)
        self.assertNotIn("RUSTFLAGS", cli_environment)
        self.assertEqual(cli_environment["CARGO_ENCODED_RUSTFLAGS"].split("\x1f"),
                         ["-Cdebuginfo=1", *remap, "-Ctarget-feature=+crt-static"])
        self.assertEqual(binding_environment["LIBSQLITE3_FLAGS"].split(), list(SQLITE_TRIM_FLAGS))
        self.assertEqual(cli_environment["LIBSQLITE3_FLAGS"].split(), list(SQLITE_TRIM_FLAGS))
        verify.assert_called_once_with(root / "target/cli-static-crt" / host / "release/markitai.exe", host)
        record = json.loads((output / "evidence.json").read_text())
        self.assertEqual(record["error"], "stop before execution")
        self.assertEqual(record["work_directory"], str(self.root / "work"))


    def zip_inputs(self):
        binary = self.root / "markitai.exe"
        binary.write_bytes(b"synthetic primary executable fixture")
        return binary, {"LICENSE": b"license", "licenses/hayro/CMAP_LICENSE.txt": b"original cmap notice"}

    def test_zip_installs_exact_payloads_in_a_unicode_directory(self):
        binary, licenses = self.zip_inputs()
        archive = self.root / "archive.zip"
        write_cli_zip(binary, archive, licenses, True)
        installed = self.root / "安装 with spaces"
        record = extract_cli_zip(archive, installed, binary, licenses, True)
        self.assertEqual(record["mcp_alias"]["kind"], "executable_copy")
        self.assertEqual(identity(installed / "markitai-mcp.exe"), identity(binary))
        self.assertFalse((installed / "mkai.exe").exists())
        self.assertEqual(set(record["attribution"]), set(licenses))
        with self.assertRaises(FileExistsError):
            extract_cli_zip(archive, installed, binary, licenses, True)

    def test_windows_zip_can_use_one_binary_for_both_launchers(self):
        binary, licenses = self.zip_inputs()
        archive = self.root / "single-cli.zip"
        write_cli_zip(binary, archive, licenses, True)
        installed = self.root / "single-cli-installed"
        record = extract_cli_zip(archive, installed, binary, licenses, True)
        for name in ["markitai.exe", "markitai-mcp.exe"]:
            self.assertFalse((installed / name).is_symlink())
            self.assertEqual(identity(installed / name), identity(binary))
        self.assertEqual(record["mcp_alias"]["kind"], "executable_copy")

    def test_zip_missing_duplicate_changed_link_and_extra_payloads_are_rejected_before_extraction(self):
        binary, licenses = self.zip_inputs()
        valid = self.root / "valid.zip"
        write_cli_zip(binary, valid, licenses, True)
        for defect in ["missing", "duplicate", "mcp-bytes", "notice-bytes", "link", "extra"]:
            broken = self.root / (defect + ".zip")
            with zipfile.ZipFile(valid) as source, zipfile.ZipFile(broken, "x") as target:
                for info in source.infolist():
                    if defect == "missing" and info.filename == "markitai-mcp.exe":
                        continue
                    content = source.read(info)
                    if defect == "mcp-bytes" and info.filename == "markitai-mcp.exe":
                        content = bytes([content[0] ^ 1]) + content[1:]
                    if defect == "notice-bytes" and info.filename == "licenses/hayro/CMAP_LICENSE.txt":
                        content = content[::-1]
                    if defect == "link" and info.filename == "markitai-mcp.exe":
                        info.create_system = 3
                        info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    target.writestr(info, content)
                if defect == "extra":
                    target.writestr("../outside", b"extra")
                elif defect == "duplicate":
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        target.writestr("LICENSE", licenses["LICENSE"])
            destination = self.root / (defect + "-installed")
            with self.subTest(defect=defect), self.assertRaises(RuntimeError):
                extract_cli_zip(broken, destination, binary, licenses, True)
            self.assertFalse(destination.exists())
        self.assertFalse((self.root / "outside").exists())

    def test_zip_attribution_cannot_collide_with_executable_or_escape(self):
        binary, _ = self.zip_inputs()
        for name in ["markitai.exe", "MARKITAI-MCP.EXE", "markitai.exe/a", "../outside", "/absolute", ".", "",
                     "C:outside", "licenses\\outside", "licenses/trailing.", "licenses/trailing ", "licenses/nul\0tail"]:
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "Unsafe"):
                write_cli_zip(binary, self.root / "unsafe.zip", {name: b"x"}, True)
            self.assertFalse((self.root / "unsafe.zip").exists())

    def documentation_inputs(self):
        return {name: ("# " + name + "\n\nOffline guide 世界.\n").encode("utf-8")
                for name in DOCUMENTATION_PATHS}

    def test_zip_offline_guides_are_separate_from_all_attribution(self):
        binary, licenses = self.zip_inputs()
        docs = self.documentation_inputs()
        archive = self.root / "documented.zip"
        write_cli_zip(binary, archive, licenses, True, docs)
        installed = self.root / "离线 安装"
        record = extract_cli_zip(archive, installed, binary, licenses, True, docs)
        self.assertEqual(set(record["attribution"]), set(licenses))
        self.assertEqual(set(record["documentation"]), set(DOCUMENTATION_PATHS))
        for name, content in {**licenses, **docs}.items():
            self.assertEqual((installed / name).read_bytes(), content)
            field = "documentation" if name in docs else "attribution"
            self.assertEqual(record[field][name], {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})

    def test_zip_document_defects_fail_before_any_extraction(self):
        binary, licenses = self.zip_inputs()
        docs = self.documentation_inputs()
        valid = self.root / "documented.zip"
        write_cli_zip(binary, valid, licenses, True, docs)
        selected = "docs/getting-started.md"
        for defect in ["missing", "duplicate", "changed", "symlink", "extra"]:
            broken = self.root / ("document-" + defect + ".zip")
            with zipfile.ZipFile(valid) as source, zipfile.ZipFile(broken, "x") as target:
                for info in source.infolist():
                    if defect == "missing" and info.filename == selected:
                        continue
                    content = source.read(info)
                    if defect == "changed" and info.filename == selected:
                        content = bytes([content[0] ^ 1]) + content[1:]
                    if defect == "symlink" and info.filename == selected:
                        info.create_system = 3
                        info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    target.writestr(info, content)
                if defect == "extra":
                    target.writestr("docs/CONTROL.md", b"private work record")
                if defect == "duplicate":
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        target.writestr(selected, docs[selected])
            destination = self.root / ("document-" + defect + "-installed")
            with self.subTest(defect=defect), self.assertRaises(RuntimeError):
                extract_cli_zip(broken, destination, binary, licenses, True, docs)
            self.assertFalse(destination.exists())

    def test_document_maps_and_collisions_are_rejected_before_archive_creation(self):
        binary, licenses = self.zip_inputs()
        docs = self.documentation_inputs()
        invalid_maps = [{}, {**docs, "docs/CONTROL.md": b"private"},
                        {**docs, "../outside": b"escape"}, {**docs, "README.md": b"\xff"}]
        for index, supplied in enumerate(invalid_maps):
            archive = self.root / f"invalid-map-{index}.zip"
            with self.subTest(index=index), self.assertRaises(RuntimeError):
                write_cli_zip(binary, archive, licenses, True, supplied)
            self.assertFalse(archive.exists())
        for index, collision in enumerate(["README.md", "readme.MD", "docs", "DOCS/cli.md", "docs/cli.md/child"]):
            supplied = {**licenses, collision: b"notice"}
            for suffix in ["zip", "tar.gz"]:
                archive = self.root / f"collision-{index}.{suffix}"
                with self.subTest(name=collision, kind=suffix), self.assertRaises(RuntimeError):
                    if suffix == "zip":
                        write_cli_zip(binary, archive, supplied, True, docs)
                    else:
                        write_single_binary_tar(binary, archive, supplied, docs)
                self.assertFalse(archive.exists())

    def test_tar_document_defects_fail_before_any_extraction(self):
        binary, licenses = self.zip_inputs()
        docs = self.documentation_inputs()
        valid = self.root / "documented.tar.gz"
        write_single_binary_tar(binary, valid, licenses, docs)
        selected = "docs/cli.md"
        for defect in ["missing", "duplicate", "changed", "symlink", "extra"]:
            broken = self.root / ("document-" + defect + ".tar.gz")
            with tarfile.open(valid, "r:gz") as source, tarfile.open(broken, "x:gz") as target:
                for member in source.getmembers():
                    if defect == "missing" and member.name == selected:
                        continue
                    content = source.extractfile(member).read() if member.isfile() else None
                    if defect == "changed" and member.name == selected:
                        content = bytes([content[0] ^ 1]) + content[1:]
                    if defect == "symlink" and member.name == selected:
                        member.type = tarfile.SYMTYPE
                        member.linkname = "../outside"
                        member.size = 0
                        content = None
                    target.addfile(member, io.BytesIO(content) if content is not None else None)
                if defect in {"extra", "duplicate"}:
                    member = tarfile.TarInfo("docs/CONTROL.md" if defect == "extra" else selected)
                    member.mode = 0o644
                    content = b"private" if defect == "extra" else docs[selected]
                    member.size = len(content)
                    target.addfile(member, io.BytesIO(content))
            destination = self.root / ("tar-" + defect + "-installed")
            with self.subTest(defect=defect), self.assertRaises(RuntimeError):
                extract_single_binary_tar(broken, destination, binary, licenses, docs)
            self.assertFalse(destination.exists())
        self.assertFalse((self.root / "outside").exists())

    @unittest.skipIf(os.name == "nt", "Unix tar installation creates relative symlinks")
    def test_tar_offline_guides_preserve_relative_aliases_and_all_notices(self):
        binary, licenses = self.zip_inputs()
        docs = self.documentation_inputs()
        archive = self.root / "documented.tar.gz"
        write_single_binary_tar(binary, archive, licenses, docs)
        installed = self.root / "离线 tar 安装"
        record = extract_single_binary_tar(archive, installed, binary, licenses, docs)
        self.assertEqual(set(record["attribution"]), set(licenses))
        self.assertEqual(set(record["documentation"]), set(DOCUMENTATION_PATHS))
        for name, content in {**licenses, **docs}.items():
            self.assertEqual((installed / name).read_bytes(), content)
        self.assertEqual(os.readlink(installed / "markitai-mcp"), "markitai")
        self.assertEqual(identity(installed / "markitai-mcp"), identity(binary))
        self.assertFalse((installed / "mkai").exists())

    def test_common_packages_include_all_portable_notices(self):
        source = Path(__file__).resolve().parents[1]
        files = package_attribution(source)
        expected = {"licenses/hayro/" + name for name in ["LICENSE_FOXIT", "CGATS_LICENSE.txt", "CMAP_LICENSE.txt",
                    "hayro-interpret-assets-README.md", "README.md"]} | {
                    "licenses/paddleocr/" + name for name in ["PaddleOCR-LICENSE", "RapidOCR-LICENSE", "README.md",
                    "provenance.json", "qppocr-LICENSE-APACHE", "qppocr-NOTICE", "malloc_buf-LICENSE-MIT"]} | {
                    "licenses/libwebp/" + name for name in ["COPYING", "PATENTS", "README.md"]} | {
                    "licenses/rav1d/" + name for name in ["COPYING", "LICENSE-dav1d-rs", "README.md"]}
        self.assertTrue(expected <= set(files))
        for name in expected:
            self.assertEqual(files[name], (source / name).read_bytes())

    def test_doctor_readiness_is_reported_without_automatic_repair(self):
        for returncode in [0, 1]:
            report = {"ocr": {"status": "warning", "message": "Local models are not installed", "optional": True}}
            result = subprocess.CompletedProcess([], returncode, json.dumps(report).encode(), b"")
            with patch("ci_packages.subprocess.run", return_value=result) as run:
                observed = doctor_probe(self.root / "markitai", self.root, {}, self.root / "doctor.log")
            self.assertEqual(observed["configuration_ready"], returncode == 0)
            self.assertEqual(observed["checks"], report)
            self.assertEqual(run.call_args.args[0], [str(self.root / "markitai"), "doctor", "--json"])
            self.assertEqual(bool(observed["limitations"]), returncode != 0)
        for returncode, payload in [(2, b'{"ocr":{"status":"error"}}'), (0, b'{}'), (0, b'{"ocr":{"status":"unknown"}}'), (1, b'[]')]:
            with patch("ci_packages.subprocess.run", return_value=subprocess.CompletedProcess([], returncode, payload, b"")):
                with self.assertRaises(RuntimeError):
                    doctor_probe(self.root / "markitai", self.root, {}, self.root / "invalid-doctor.log")

    def test_mcp_probe_uses_real_pipes_and_rejects_partial_protocol(self):
        # An independent Python peer tests transport/error handling, not Markitai support.
        program = self.root / "peer.py"
        program.write_text("""import json,sys,time
mode=sys.argv[1]
for line in sys.stdin:
    request=json.loads(line)
    method=request['method']
    if method=='initialize':
        if mode=='timeout':
            time.sleep(5)
        result={'protocolVersion':'2025-11-25'}
    elif method=='tools/list':
        names=['convert_document','convert_url','batch_convert','job_status']
        result={'tools':[{'name':n} for n in names[:3 if mode=='partial' else 4]]}
    else:
        continue
    response={'jsonrpc':'2.0','id':request['id']+(1 if mode=='wrong-id' else 0),'result':result}
    print(json.dumps(response),flush=True)
""", encoding="utf-8")
        real_popen = subprocess.Popen
        for mode in ["valid", "partial", "wrong-id", "timeout"]:
            def start(command, **kwargs):
                return real_popen([sys.executable, str(program), mode], **kwargs)
            with patch("ci_packages.subprocess.Popen", side_effect=start):
                if mode == "valid":
                    observed = mcp_probe(program, self.root, os.environ.copy(), self.root / "peer-valid.log", timeout=2)
                    self.assertEqual(observed["exit_code"], 0)
                    self.assertEqual(len(observed["tools"]), 4)
                else:
                    with self.assertRaises(Exception):
                        mcp_probe(program, self.root, os.environ.copy(), self.root / (mode + ".log"), timeout=0.2)

    def test_windows_cmd_uses_node_and_a_real_cli_without_a_shell(self):
        directory = self.root / "Node & tools"
        cli = directory / "node_modules/npm/bin/npm-cli.js"
        cli.parent.mkdir(parents=True)
        cli.write_text("fixture", encoding="utf-8")
        node = directory / "node.exe"
        npm = directory / "npm.cmd"
        self.assertEqual(npm_command(npm, node, "win32"), [str(node), str(cli)])
        cli.unlink()
        with self.assertRaisesRegex(RuntimeError, "npm-cli.js"):
            npm_command(npm, node, "win32")
        self.assertEqual(npm_command("/bin/npm", None, "linux"), ["/bin/npm"])

    def test_windows_zip_contains_regular_mcp_bytes_with_matching_identity(self):
        binary = self.root / "markitai.exe"
        binary.write_bytes(b"MZ" + bytes(range(256)) * 7)
        archive = self.root / "windows.zip"
        licenses = {"LICENSE": b"license", "licenses/example/LICENSE": b"upstream"}
        write_cli_zip(binary, archive, licenses, True)
        with zipfile.ZipFile(archive) as bundle:
            self.assertEqual(set(bundle.namelist()), {"markitai.exe", "markitai-mcp.exe", *licenses})
            self.assertEqual(bundle.read("markitai-mcp.exe"), binary.read_bytes())
            self.assertFalse(any(name.endswith(".cmd") for name in bundle.namelist()))
            for name, content in licenses.items():
                self.assertEqual(bundle.read(name), content)

    @unittest.skipIf(os.name == "nt", "Unix ZIP aliases are extracted on a native Unix host")
    def test_unix_zip_keeps_the_relative_mcp_symlink(self):
        binary = self.root / "markitai"
        binary.write_bytes(b"native CLI")
        archive = self.root / "unix.zip"
        write_cli_zip(binary, archive, {}, False)
        with zipfile.ZipFile(archive) as bundle:
            alias = bundle.getinfo("markitai-mcp")
            self.assertEqual(alias.external_attr >> 16, 0o120777)
            self.assertEqual(bundle.read(alias), b"markitai")
        installed = self.root / "Unix 安装 with spaces"
        record = extract_cli_zip(archive, installed, binary, {}, False)
        self.assertTrue((installed / "markitai-mcp").is_symlink())
        self.assertEqual(os.readlink(installed / "markitai-mcp"), "markitai")
        self.assertEqual(record["mcp_alias"]["kind"], "symlink")
        self.assertEqual(identity(installed / "markitai-mcp"), identity(binary))

    def test_same_size_and_mtime_source_change_is_detected(self):
        source = self.root / "source.rs"
        source.write_bytes(b"old bytes")
        first = source_snapshot(self.root, ["source.rs"])
        timestamp = source.stat().st_mtime_ns
        source.write_bytes(b"new bytes")
        os.utime(source, ns=(timestamp, timestamp))
        self.assertNotEqual(first, source_snapshot(self.root, ["source.rs"]))
        source.unlink()
        with self.assertRaisesRegex(RuntimeError, "missing"):
            source_snapshot(self.root, ["source.rs"])

    @unittest.skipIf(os.name == "nt", "symlink privileges are host dependent")
    def test_symlink_source_tracks_target_bytes_and_rejects_external_files(self):
        source = self.root / "actual.rs"
        source.write_bytes(b"one")
        link = self.root / "alias.rs"
        link.symlink_to(source.name)
        first = source_snapshot(self.root, ["alias.rs"])
        source.write_bytes(b"two")
        self.assertNotEqual(first, source_snapshot(self.root, ["alias.rs"]))
        link.unlink()
        link.symlink_to(self.root.parent)
        with self.assertRaisesRegex(RuntimeError, "in-repository"):
            source_snapshot(self.root, ["alias.rs"])

    def test_node_notice_must_be_a_real_file_with_exact_bytes(self):
        for mode in ["missing", "symlink", "different", "valid"]:
            package = self.root / f"{mode}.tgz"
            with tarfile.open(package, "w:gz") as archive:
                if mode != "missing":
                    member = tarfile.TarInfo("package/NOTICE")
                    if mode == "symlink":
                        member.type = tarfile.SYMTYPE
                        member.linkname = "LICENSE"
                        archive.addfile(member)
                    else:
                        value = b"notice" if mode == "valid" else b"changed"
                        member.size = len(value)
                        archive.addfile(member, io.BytesIO(value))
            if mode == "valid":
                verify_node_licenses(package, {"NOTICE": b"notice"})
            else:
                with self.assertRaises(RuntimeError):
                    verify_node_licenses(package, {"NOTICE": b"notice"})

    def test_packed_filename_reads_npm_11_and_12_pack_json(self):
        self.assertEqual(packed_filename('[{"name": "a", "filename": "a-1.0.0.tgz"}]'), "a-1.0.0.tgz")
        self.assertEqual(packed_filename('{"a": {"name": "a", "filename": "a-1.0.0.tgz"}}'), "a-1.0.0.tgz")
        for stdout in ['[]', '{}', '[{"filename": "a.tgz"}, {"filename": "b.tgz"}]', '[{"name": "a"}]',
                       '[{"filename": "../a.tgz"}]', '"a.tgz"']:
            with self.assertRaises(RuntimeError):
                packed_filename(stdout)

    @unittest.skipUnless(shutil.which("npm"), "npm required for actual archive regression")
    def test_npm_preserves_nested_original_manifest_and_hidden_provenance(self):
        licenses = {
            "NOTICE": b"fixture notice\n",
            "licenses/upstream/local-evidence/example/Cargo.toml.orig": b"original bytes\n",
            "licenses/upstream/local-evidence/example/.cargo_vcs_info.json": b'{}\n',
        }
        directories = stage_node_licenses(self.root, licenses)
        (self.root / "package.json").write_text(json.dumps({
            "name": "markitai-attribution-fixture", "version": "1.0.0", "files": [*licenses, *directories]
        }), encoding="utf-8")
        result = bounded_run.run([*npm_command(shutil.which("npm"), shutil.which("node")),
                                  "pack", "--json", "--ignore-scripts", "--offline"],
                                 cwd=self.root, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        package = self.root / packed_filename(result.stdout)
        verify_node_licenses(package, licenses)
        with tarfile.open(package) as archive:
            self.assertFalse(any(name.endswith(".npmignore") for name in archive.getnames()))

    def test_supplemented_wheel_retains_native_bytes_and_has_verifiable_record(self):
        source = self.root / "raw.whl"
        target = self.root / "final.whl"
        original = {"markitai/_native.so": bytes(range(256)) * 4,
                    "markitai/__init__.py": b"# fixture\n",
                    "markitai-1.dist-info/METADATA": b"Metadata-Version: 2.4\nName: markitai\n",
                    "markitai-1.dist-info/RECORD": b"old record\n"}
        with zipfile.ZipFile(source, "x") as archive:
            for name, data in original.items():
                archive.writestr(name, data)
        raw = source.read_bytes()
        result = supplement_wheel_licenses(source, target, {"LICENSE": b"license", "NOTICE": b"notice"})
        self.assertEqual(source.read_bytes(), raw)
        self.assertNotEqual(result["original"]["sha256"], result["supplemented"]["sha256"])
        with zipfile.ZipFile(target) as archive:
            for name, data in original.items():
                if not name.endswith("/RECORD"):
                    self.assertEqual(archive.read(name), data)
            rows = list(csv.reader(io.StringIO(archive.read("markitai-1.dist-info/RECORD").decode())))
            self.assertEqual({row[0] for row in rows}, set(archive.namelist()))
            for name, digest, size in rows:
                if name.endswith("/RECORD"):
                    self.assertEqual((digest, size), ("", ""))
                else:
                    value = archive.read(name)
                    expected = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b"=").decode()
                    self.assertEqual((digest, size), ("sha256=" + expected, str(len(value))))
            self.assertEqual(archive.read("markitai-1.dist-info/licenses/NOTICE"), b"notice")
        with self.assertRaises(FileExistsError):
            supplement_wheel_licenses(source, target, {})

    def test_a_program_added_to_a_wheel_is_executable_and_recorded(self):
        source = self.root / "raw.whl"
        target = self.root / "final.whl"
        program = self.root / "reader"
        program.write_bytes(b"program bytes")
        with zipfile.ZipFile(source, "x") as archive:
            archive.writestr("markitai/__init__.py", b"# fixture\n")
            archive.writestr("markitai-1.dist-info/RECORD", b"old record\n")
        supplement_wheel_licenses(source, target, {}, programs={"markitai/reader": program})
        with zipfile.ZipFile(target) as archive:
            self.assertEqual(archive.read("markitai/reader"), b"program bytes")
            self.assertEqual((archive.getinfo("markitai/reader").external_attr >> 16) & 0o777, 0o755)
            rows = list(csv.reader(io.StringIO(archive.read("markitai-1.dist-info/RECORD").decode())))
            digest = base64.urlsafe_b64encode(hashlib.sha256(b"program bytes").digest()).rstrip(b"=").decode()
            self.assertIn(["markitai/reader", "sha256=" + digest, "13"], rows)

    def test_windows_zip_supports_tiny_launcher_shim_for_mcp(self):
        from ci_packages import windows_shim_command
        binary = self.root / "markitai.exe"
        shim = self.root / "markitai-shim.exe"
        binary.write_bytes(b"MZ" + b"main-cli-payload" * 4096)
        shim.write_bytes(b"MZ" + b"tiny-shim")
        archive = self.root / "shimmed.zip"
        licenses = {"LICENSE": b"MIT", "NOTICE": b"notice"}
        write_cli_zip(binary, archive, licenses, True, mcp=shim)
        installed = self.root / "installed-shim"
        record = extract_cli_zip(archive, installed, binary, licenses, True, mcp=shim)
        self.assertEqual(record["mcp_alias"]["kind"], "launcher_shim")
        self.assertEqual(identity(installed / "markitai.exe"), identity(binary))
        self.assertFalse((installed / "mkai.exe").exists())
        self.assertEqual(identity(installed / "markitai-mcp.exe"), identity(shim))
        cmd = windows_shim_command(Path(__file__).resolve().parents[1], "x86_64-pc-windows-msvc", shim)
        self.assertEqual(cmd[0], "rustc")
        self.assertIn("/NODEFAULTLIB", " ".join(cmd))

    def test_windows_version_res_encodes_valid_vs_version_info_for_shim(self):
        import struct
        from ci_packages import build_windows_version_res, windows_shim_command, write_windows_version_res
        res = build_windows_version_res(
            version="2.4.1-rc.1",
            file_description="Markitai MCP Launcher",
            original_filename="markitai-mcp.exe",
        )
        # 32-byte empty header + 32-byte RT_VERSION header + padded VS_VERSION_INFO payload.
        self.assertEqual(len(res) % 4, 0)
        self.assertEqual(struct.unpack_from("<IIHHHH", res, 0), (0, 32, 0xFFFF, 0, 0xFFFF, 0))
        data_size, hdr_size, type_mark, type_id, name_mark, name_id = struct.unpack_from("<IIHHHH", res, 32)
        self.assertEqual((hdr_size, type_mark, type_id, name_mark, name_id), (32, 0xFFFF, 16, 0xFFFF, 1))
        payload = res[64:64 + data_size]
        self.assertIn(struct.pack("<I", 0xFEEF04BD), payload)
        # Fixed version uses numeric major.minor.patch.0 even for prereleases.
        self.assertIn(struct.pack("<II", (2 << 16) | 4, 1 << 16), payload)
        for text in ("ProductName", "Markitai", "ProductVersion", "2.4.1-rc.1",
                     "OriginalFilename", "markitai-mcp.exe", "CompanyName", "Ynewtime"):
            self.assertIn((text + "\0").encode("utf-16-le"), payload)
        res_path = write_windows_version_res(
            self.root / "shim.res",
            version="2.4.1",
            file_description="Markitai MCP Launcher",
            original_filename="markitai-mcp.exe",
        )
        cmd = windows_shim_command(Path(__file__).resolve().parents[1], "x86_64-pc-windows-msvc",
                                   self.root / "markitai-shim.exe", version_res=res_path)
        self.assertIn(f"link-arg={res_path}", cmd)

    def test_single_binary_tar_supports_xz_compression(self):
        binary = self.root / "markitai"
        binary.write_bytes(b"\x7fELF" + b"markitai-payload" * 4096)
        licenses = {"LICENSE": b"MIT", "NOTICE": b"notice"}
        gz = self.root / "cli.tar.gz"
        xz = self.root / "cli.tar.xz"
        write_single_binary_tar(binary, gz, licenses)
        write_single_binary_tar(binary, xz, licenses)
        self.assertLess(xz.stat().st_size, gz.stat().st_size)
        extracted = self.root / "unpacked-xz"
        record = extract_single_binary_tar(xz, extracted, binary, licenses)
        self.assertEqual(record["executable"], identity(binary))
        self.assertEqual((extracted / "LICENSE").read_bytes(), b"MIT")


if __name__ == "__main__":
    unittest.main()
