"""desktop_web_build.py with synthetic archives and mocked native builds; no compilers, WiX or network."""
from pathlib import Path
from unittest import mock
import contextlib
import gzip
import hashlib
import io
import json
import lzma
import os
import plistlib
import re
import shutil
import stat
import struct
import tarfile
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
import zipfile
import zlib

import bounded_run
import desktop_web_build
from desktop_web_build import (APP_CONFIG, APP_DIR, DEB_DESCRIPTION, ENTRY_KEYS, PLATFORMS, SHIPPED, STAMP,
                               archive_key, archive_source, build, check_artifacts, layout, read_ar,
                               sources_key, stage)
from release_build import TARGETS, archive_name

ROOT = Path(__file__).resolve().parents[1]
VERSION = "9.8.7"
TARGET = "aarch64-apple-darwin"


def tar_archive(path, version=VERSION):
    members = [("markitai", 0o755, f"#!/bin/sh\necho markitai {version}\n".encode()),
               ("LICENSE", 0o644, b"MIT"), ("NOTICE", 0o644, b"notice"),
               ("licenses/upstream/inventory.json", 0o644, b"{}"),
               ("vendor/web/preact-LICENSE", 0o644, b"preact"), ("README.md", 0o644, b"# guide")]
    with tarfile.open(path, "w:gz") as bundle:
        for name, mode, data in members:
            info = tarfile.TarInfo(name)
            info.mode, info.size = mode, len(data)
            bundle.addfile(info, io.BytesIO(data))
        for name in ["markitai-mcp"]:
            info = tarfile.TarInfo(name)
            info.type, info.linkname, info.mode = tarfile.SYMTYPE, "markitai", 0o777
            bundle.addfile(info)
    return path


def zip_archive(path):
    with zipfile.ZipFile(path, "w") as bundle:
        for name in ["markitai.exe", "markitai-mcp.exe"]:
            bundle.writestr(name, b"MZ")
        bundle.writestr("LICENSE", b"MIT")
        bundle.writestr("NOTICE", b"notice")
    return path


class Checkout:
    """A synthetic repository root: Cargo.toml and desktop/native/app.json."""

    def __init__(self, directory, cargo=VERSION, app=VERSION):
        self.root = Path(directory) / "repo"
        (self.root / APP_DIR).mkdir(parents=True)
        (self.root / "Cargo.toml").write_text(f'[workspace.package]\nversion = "{cargo}"\nlicense-file = "LICENSE"\n',
                                              encoding="utf-8")
        (self.root / "LICENSE").write_text("MIT + NO CLAUDE License (MITNC-1.0)\nSPDX-License-Identifier: LicenseRef-MITNC-1.0\n\nCopyright (c) 2026 Ynewtime\n", encoding="utf-8")
        cfg = json.loads((ROOT / APP_DIR / APP_CONFIG).read_text(encoding="utf-8"))
        cfg["version"] = app
        (self.root / APP_DIR / APP_CONFIG).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        self.archives = Path(directory) / "archives"
        self.archives.mkdir()

    def stage(self, archive, sums=None, host_system="none/none"):
        with contextlib.redirect_stdout(io.StringIO()):
            return stage(archive, sums, root=self.root, host_system=host_system)

    @property
    def resources(self):
        return self.root / APP_DIR / "resources"


class StageTests(unittest.TestCase):
    def setUp(self):
        bounded_run.watch(self)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.repo = Checkout(directory.name)
        self.directory = Path(directory.name)

    def archive(self, version=VERSION, target=TARGET):
        return tar_archive(self.repo.archives / archive_name(version, target))

    def test_stage_places_the_program_and_every_licence(self):
        # All three platforms use the native C11/ObjC shell (no Go runtime or licenses/go/).
        stamp = self.repo.stage(self.archive())
        program = self.repo.resources / "darwin-arm64/bin/markitai"
        if os.name != "nt":  # Windows files have no executable bit
            self.assertEqual(stat.S_IMODE(program.stat().st_mode), 0o755)
        files = sorted(path.relative_to(self.repo.resources).as_posix()
                       for path in self.repo.resources.rglob("*") if path.is_file())
        self.assertEqual(files, [
            ".stage.json",
            "darwin-arm64/bin/markitai",
            "licenses/markitai/LICENSE",
            "licenses/markitai/NOTICE",
            "licenses/markitai/licenses/upstream/inventory.json",
            "licenses/markitai/vendor/web/preact-LICENSE",
        ])
        self.assertEqual((stamp["version"], stamp["platform"]), (VERSION, "darwin/arm64"))

        linux_stamp = self.repo.stage(self.archive(target="x86_64-unknown-linux-gnu"))
        linux_files = sorted(path.relative_to(self.repo.resources).as_posix()
                             for path in self.repo.resources.rglob("*") if path.is_file())
        self.assertEqual(linux_files, [
            ".stage.json",
            "licenses/markitai/LICENSE",
            "licenses/markitai/NOTICE",
            "licenses/markitai/licenses/upstream/inventory.json",
            "licenses/markitai/vendor/web/preact-LICENSE",
            "linux-amd64/bin/markitai",
        ])
        self.assertEqual((linux_stamp["version"], linux_stamp["platform"]), (VERSION, "linux/amd64"))

        win_stamp = self.repo.stage(zip_archive(self.repo.archives / archive_name(VERSION, "x86_64-pc-windows-msvc")))
        win_files = sorted(path.relative_to(self.repo.resources).as_posix()
                           for path in self.repo.resources.rglob("*") if path.is_file())
        self.assertEqual(win_files, [
            ".stage.json",
            "licenses/markitai/LICENSE",
            "licenses/markitai/NOTICE",
            "windows-amd64/bin/markitai.exe",
        ])
        self.assertEqual((win_stamp["version"], win_stamp["platform"]), (VERSION, "windows/amd64"))

    def test_restage_starts_from_nothing(self):
        self.repo.stage(self.archive())
        (self.repo.resources / "darwin-arm64/bin/stale").write_bytes(b"x")
        self.repo.stage(zip_archive(self.repo.archives / archive_name(VERSION, "x86_64-pc-windows-msvc")))
        self.assertFalse((self.repo.resources / "darwin-arm64").exists())
        program = self.repo.resources / "windows-amd64/bin/markitai.exe"
        self.assertEqual(program.read_bytes(), b"MZ")
        self.assertEqual(json.loads((self.repo.resources / ".stage.json").read_text())["platform"], "windows/amd64")

    def test_checksums_are_checked(self):
        archive = self.archive()
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        sums = self.directory / "SHA256SUMS"
        sums.write_text(f"{digest}  {archive.name}\n{'0' * 64}  other.tar.gz\n", encoding="utf-8")
        self.repo.stage(archive, sums)
        sums.write_text(f"{'0' * 64}  {archive.name}\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "differs"):
            self.repo.stage(archive, sums)
        sums.write_text(f"{digest}  other.tar.gz\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "does not list"):
            self.repo.stage(archive, sums)

    def test_an_archive_of_another_version_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "not a markitai 9.8.7 release archive"):
            self.repo.stage(self.archive(version="9.8.6"))
        renamed = self.repo.archives / "markitai.tar.gz"
        shutil.copyfile(self.archive(), renamed)
        with self.assertRaises(SystemExit):
            self.repo.stage(renamed)
        self.assertFalse(self.repo.resources.exists())

    def test_app_json_must_name_the_workspace_version(self):
        repo = Checkout(self.directory / "drift", cargo=VERSION, app="9.8.6")
        with self.assertRaisesRegex(SystemExit, "desktop/native/app.json says 9.8.6, Cargo.toml 9.8.7"):
            repo.stage(tar_archive(repo.archives / archive_name(VERSION, TARGET)))

    def test_a_program_that_names_another_version_is_refused_where_it_runs(self):
        host = desktop_web_build.host_platform()
        target = PLATFORMS[host] if host in ("darwin/arm64", "linux/amd64") else TARGET
        archive = tar_archive(self.repo.archives / archive_name(VERSION, target), version="9.8.6")
        if target != TARGET or host == "darwin/arm64":
            with self.assertRaisesRegex(SystemExit, "printed 'markitai 9.8.6'"):
                self.repo.stage(archive, host_system=host)
        self.repo.stage(archive)

    def test_a_program_without_supervised_handshake_is_refused_where_it_runs(self):
        host = desktop_web_build.host_platform()
        if host not in ("darwin/arm64", "linux/amd64"):
            return
        target = PLATFORMS[host]
        archive = tar_archive(self.repo.archives / archive_name(VERSION, target), version=VERSION)
        with self.assertRaisesRegex(SystemExit, "ready pipe"):
            self.repo.stage(archive, host_system=host)
        self.assertFalse(self.repo.resources.exists())

    def test_stale_stage_without_handshake_protocol_is_refused_by_build(self):
        self.repo.stage(self.archive())
        stamp_path = self.repo.resources / STAMP
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        stamp.pop("handshake", None)
        stamp_path.write_text(json.dumps(stamp), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "handshake=2"):
            build("darwin/arm64", root=self.repo.root)

    def test_a_failed_stage_keeps_the_resources_staged_before(self):
        before = self.repo.stage(self.archive())
        sums = self.directory / "BADSUMS"
        sums.write_text(f"{'0' * 64}  {archive_name(VERSION, 'x86_64-pc-windows-msvc')}\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.repo.stage(zip_archive(self.repo.archives / archive_name(VERSION, "x86_64-pc-windows-msvc")), sums)
        self.assertEqual(json.loads((self.repo.resources / ".stage.json").read_text()), before)
        self.assertTrue((self.repo.resources / "darwin-arm64/bin/markitai").is_file())


class ArchiveKeyTests(unittest.TestCase):
    """The cache key of the CLI archive: the files it is built from, and no others."""
    INSIDE = [".gitattributes", "Cargo.lock", "Cargo.toml", "LICENSE", "NOTICE", "README.md", "llms.txt",
              "crates/markitai-core/src/lib.rs", "crates/markitai-core/tests/fixtures/config_defaults.json",
              "crates/markitai-cli/src/server/web/dist/app.js.gz", "crates/markitai-vision/src/lib.rs",
              "docs/cli.md", "docs/schema/document-v1.schema.json", "licenses/pricing/provenance.json",
              "scripts/release_build.py", "scripts/release_container.sh", "vendor/lopdf/src/lib.rs"]
    OUTSIDE = [".github/workflows/release.yml", "AGENTS.md", "CHANGELOG.md", "Cargo.lock.orig",
               "bindings/python/pyproject.toml", "crates/markitai-core/tests/pdf_structural_gate.rs",
               "crates/markitai-cli/tests/workflows.rs", "crates/markitai-vision/tests/vision.rs",
               "desktop/icon.png", "desktop/native/app.json",
               "desktop/native/core/mw_lifecycle.c", "docs/ci.md",
               "docs/desktop-web.md", "docs/development.md", "docs/schema.md", "scripts/desktop_web_build.py",
               "scripts/desktop_web_install.py", "scripts/install/setup.sh", "scripts/test_release_build.py",
               "tests/support/bounded_read.rs", "docs/package.json"]

    @staticmethod
    def listing(blobs):
        return b"".join(f"100644 blob {blob * 40}\t{path}".encode() + b"\0" for path, blob in blobs.items())

    def test_the_key_takes_what_the_archive_is_built_from(self):
        for path in self.INSIDE:
            self.assertTrue(archive_source(path), path)
        for path in self.OUTSIDE:
            self.assertFalse(archive_source(path), path)

    def test_only_a_changed_source_changes_the_key(self):
        tree = dict.fromkeys(self.INSIDE + self.OUTSIDE, "a")
        key = sources_key(self.listing(tree))
        self.assertRegex(key, "^[0-9a-f]{16}$")
        self.assertEqual(sources_key(self.listing(dict(reversed(tree.items())))), key)
        for path in self.OUTSIDE:
            self.assertEqual(sources_key(self.listing({**tree, path: "b"})), key, path)
            self.assertEqual(sources_key(self.listing({name: blob for name, blob in tree.items() if name != path})),
                             key, path)
        for path in self.INSIDE:
            self.assertNotEqual(sources_key(self.listing({**tree, path: "b"})), key, path)
            self.assertNotEqual(sources_key(self.listing({name: blob for name, blob in tree.items() if name != path})),
                                key, path)
        # A file that becomes executable is another file of the same bytes.
        self.assertNotEqual(sources_key(self.listing(tree).replace(b"100644 blob " + b"a" * 40 + b"\tscripts/release",
                                                                   b"100755 blob " + b"a" * 40 + b"\tscripts/release")), key)

    def test_every_file_a_crate_compiles_in_is_in_the_key(self):
        # include_str!("../../../../docs/schema/x.json"): a file outside the crates that changes the program.
        included = re.compile(r'include(?:_str|_bytes)?!\(\s*(concat!\(\s*env!\("CARGO_MANIFEST_DIR"\)\s*,\s*)?"([^"]+)"')
        outside = set()
        for source in sorted((ROOT / "crates").rglob("*.rs")):
            relative_source = source.relative_to(ROOT).as_posix()
            if ("node_modules" in source.parts or "/tests/" in relative_source
                    or source.name == "tests.rs" or source.name.endswith("_tests.rs")):
                continue
            # Release CLI builds never compile `#[cfg(test)]` blocks.
            production = source.read_text(encoding="utf-8").split("#[cfg(test)]", 1)[0]
            for from_manifest, target in included.findall(production):
                base = source.parent
                if from_manifest:
                    base = next(parent for parent in source.parents if (parent / "Cargo.toml").is_file())
                    target = target.lstrip("/")
                path = Path(os.path.normpath(base / target))
                self.assertTrue(path.is_relative_to(ROOT), f"{source}: {target}")
                relative = path.relative_to(ROOT).as_posix()
                self.assertTrue(archive_source(relative), f"{source.relative_to(ROOT)} compiles in {relative}")
                if not relative.startswith("crates/"):
                    outside.add(relative)
        # The scan is alive: the crates do compile in files that are not theirs.
        self.assertTrue(outside)

    def test_the_workflow_keeps_the_archive_under_that_key(self):
        workflow = (ROOT / ".github/workflows/desktop-web.yml").read_text(encoding="utf-8")
        self.assertIn("sources=$(python scripts/desktop_web_build.py archive-key)\n", workflow)
        self.assertIn('echo "key=desktop-web-cli-fast-v1-$TARGET-$RUSTUP_TOOLCHAIN-$sources" >> "$GITHUB_OUTPUT"', workflow)
        self.assertIn("CARGO_PROFILE_RELEASE_LTO: 'off'", workflow)
        self.assertIn("CARGO_PROFILE_RELEASE_CODEGEN_UNITS: '16'", workflow)
        self.assertIn("-e CARGO_PROFILE_RELEASE_LTO -e CARGO_PROFILE_RELEASE_CODEGEN_UNITS", workflow)
        self.assertIn('prefix="desktop-web-cargo-v1-$TARGET-rust$RUSTUP_TOOLCHAIN"', workflow)
        self.assertNotIn("ls-tree", workflow)
        self.assertNotIn("setup-go", workflow)
        self.assertRegex(archive_key(), "^[0-9a-f]{16}$")


class RegistryTests(unittest.TestCase):
    def test_platforms_are_the_release_targets(self):
        self.assertEqual(sorted(PLATFORMS.values()), sorted(TARGETS))
        self.assertLessEqual(SHIPPED, PLATFORMS.keys())
        for platform, target in PLATFORMS.items():
            goos, goarch = platform.split("/")
            self.assertIn({"darwin": "apple-darwin", "linux": "linux-gnu", "windows": "windows-msvc"}[goos], target)
            self.assertTrue(target.startswith({"arm64": "aarch64-", "amd64": "x86_64-"}[goarch]))

    def test_no_artifact_takes_the_cli_archive_prefix(self):
        check_artifacts(["Markitai.app", "markitai-2.3.2-arm64.dmg", "markitai-2.3.2-amd64.msi", "SHA256SUMS"])
        with self.assertRaisesRegex(SystemExit, "markitai-cli-v2.3.2-arm64.dmg"):
            check_artifacts(["Markitai.app", "markitai-cli-v2.3.2-arm64.dmg"])

    def test_app_json_metadata(self):
        cfg = json.loads((ROOT / APP_DIR / APP_CONFIG).read_text(encoding="utf-8"))
        self.assertEqual((cfg["name"], cfg["slug"], cfg["identifier"], cfg["linux"]["command"]),
                         ("Markitai", "markitai", "dev.markitai.app", "markitai-desktop"))
        self.assertFalse(cfg["slug"].startswith(desktop_web_build.CLI_ASSET_PREFIX))

    def test_macos_native_plist_and_clang_command(self):
        cfg = json.loads((ROOT / APP_DIR / APP_CONFIG).read_text(encoding="utf-8"))
        prod = desktop_web_build.macos_info_plist(cfg, "9.8.7", e2e=False)
        self.assertEqual(prod["CFBundleIdentifier"], "dev.markitai.app")
        self.assertEqual(prod["CFBundleName"], "Markitai")
        self.assertEqual(prod["CFBundleDisplayName"], "Markitai")
        self.assertEqual(prod["CFBundleExecutable"], "Markitai")
        self.assertEqual(prod["CFBundleShortVersionString"], "9.8.7")
        self.assertEqual(prod["CFBundleLocalizations"], ["en", "zh-Hans", "ja"])
        e2e = desktop_web_build.macos_info_plist(cfg, "9.8.7", e2e=True)
        self.assertEqual(e2e["CFBundleIdentifier"], "dev.markitai.app.e2e")
        rel_cmd = desktop_web_build.macos_clang_command(ROOT, "darwin/arm64", Path("out"), e2e=False)
        self.assertIn("-flto", rel_cmd)
        self.assertNotIn("-DMARKITAI_E2E=1", rel_cmd)
        e2e_cmd = desktop_web_build.macos_clang_command(ROOT, "darwin/arm64", Path("out"), e2e=True)
        self.assertIn("-DMARKITAI_E2E=1", e2e_cmd)
        self.assertNotIn("-flto", e2e_cmd)

    def test_linux_native_cc_command(self):
        rel_cmd = desktop_web_build.linux_cc_command(ROOT, Path("out"), e2e=False, cc="gcc")
        self.assertEqual(rel_cmd[0], "gcc")
        self.assertIn("-flto", rel_cmd)
        self.assertIn("-Wl,--gc-sections", rel_cmd)
        self.assertIn("-ldl", rel_cmd)
        self.assertNotIn("-DMARKITAI_E2E=1", rel_cmd)
        self.assertFalse(any(p.endswith("mw_linux_e2e.c") for p in rel_cmd))
        e2e_cmd = desktop_web_build.linux_cc_command(ROOT, Path("out"), e2e=True, cc="gcc")
        self.assertIn("-DMARKITAI_E2E=1", e2e_cmd)
        self.assertNotIn("-flto", e2e_cmd)
        self.assertTrue(any(p.endswith("mw_linux_e2e.c") for p in e2e_cmd))

    def test_windows_native_cl_command_and_resources(self):
        rel_cmd = desktop_web_build.windows_cl_command(ROOT, Path("out.exe"), Path("obj"), Path("app.res"), e2e=False)
        self.assertEqual(rel_cmd[0], "cl")
        self.assertIn("/std:c11", rel_cmd)
        self.assertIn("/W4", rel_cmd)
        self.assertIn("/WX", rel_cmd)
        self.assertIn("/GL", rel_cmd)
        self.assertIn("/LTCG", rel_cmd)
        self.assertIn("app.res", rel_cmd)
        self.assertNotIn("/DMARKITAI_E2E=1", rel_cmd)
        self.assertFalse(any(p.endswith("mw_windows_e2e.c") for p in rel_cmd))

        e2e_cmd = desktop_web_build.windows_cl_command(ROOT, Path("out.exe"), Path("obj"), Path("app.res"), e2e=True)
        self.assertIn("/DMARKITAI_E2E=1", e2e_cmd)
        self.assertNotIn("/LTCG", e2e_cmd)
        self.assertTrue(any(p.endswith("mw_windows_e2e.c") for p in e2e_cmd))

        self.assertEqual(desktop_web_build.msi_version("9.8.7"), "9.8.7")
        self.assertEqual(desktop_web_build.msi_version("9.8.7-rc.1"), "9.8.7")
        with self.assertRaises(SystemExit):
            desktop_web_build.msi_version("256.0.0")

        frames = desktop_web_build.make_ico_frames(ROOT / "desktop/icon.png")
        self.assertEqual([sz for sz, _ in frames], [16, 32, 48, 256])
        ico = desktop_web_build.build_ico_bytes(frames)
        self.assertEqual(struct.unpack("<HHH", ico[:6]), (0, 1, 4))
        res = desktop_web_build.build_windows_app_res("9.8.7", frames)
        self.assertTrue(res.startswith(b"\x00\x00\x00\x00\x20\x00\x00\x00"))
        self.assertIn(b"PerMonitorV2", res)
        self.assertIn("Markitai.exe".encode("utf-16-le"), res)

        rtf = desktop_web_build.license_to_rtf("MIT {License}\nLine 2\\end\n")
        self.assertTrue(rtf.startswith("{\\rtf1\\ansi"))
        self.assertIn("\\{License\\}\\par", rtf)
        self.assertIn("Line 2\\\\end\\par", rtf)

    def test_wix_xml_sources_are_well_formed(self):
        wix_dir = ROOT / APP_DIR / "windows" / "wix"
        wxs_path = wix_dir / "Markitai.wxs"
        self.assertTrue(wxs_path.is_file())
        wxs_text = wxs_path.read_text(encoding="utf-8")
        # Multi-language transforms require one shared ProductCode across cultures and IgnoreLanguage="yes".
        self.assertIn('ProductCode="$(var.ProductCode)"', wxs_text)
        self.assertIn('IgnoreLanguage="yes"', wxs_text)
        # Default desktop directory must stay distinct from standalone CLI `%LOCALAPPDATA%\Programs\markitai`.
        self.assertIn('Id="INSTALLFOLDER" Name="Markitai Desktop"', wxs_text)
        # Remember Property pattern: preserve explicit INSTALLFOLDER while restoring on uninstall/upgrade.
        self.assertIn('Action="SetInstallFolderFromMsi"', wxs_text)
        self.assertIn('Condition="PREV_INSTALLFOLDER AND (Installed OR NOT INSTALLFOLDER)"', wxs_text)
        self.assertIn('Before="CostInitialize"', wxs_text)
        # Legacy NSIS migration must be pure-MSI transactional cleanup (never execute external UninstallString),
        # verified by requiring both Markitai.exe and Uninstall.exe in LEGACY_NSIS_DIR.
        self.assertNotIn("UninstallLegacyNsis", wxs_text)
        self.assertNotIn("CloseApplication", wxs_text)
        root_xml = ET.parse(wxs_path).getroot()
        ns = {"w": "http://wixtoolset.org/schemas/v4/wxs"}
        self.assertIsNone(root_xml.find(".//w:RegistrySearch[@Name='UninstallString']", ns))
        legacy_comp = root_xml.find(".//w:Component[@Id='LegacyNsisCleanup']", ns)
        self.assertIsNotNone(legacy_comp)
        cond = legacy_comp.attrib.get("Condition", "")
        for prop in ("NOT Installed", "LEGACY_NSIS_DIR", "LEGACY_NSIS_EXE", "LEGACY_NSIS_UNINSTALLER"):
            self.assertIn(prop, cond)
        self.assertIsNotNone(legacy_comp.find("w:RemoveRegistryKey[@Id='RemoveLegacyNsisKey']", ns))
        self.assertIsNotNone(legacy_comp.find("w:RemoveFile[@Id='RemoveLegacyNsisUninstaller']", ns))
        main_comp = root_xml.find(".//w:Component[@Id='MainExecutable']", ns)
        self.assertIsNotNone(main_comp)
        self.assertIsNone(main_comp.find("w:RemoveRegistryKey[@Id='RemoveLegacyNsisKey']", ns))
        for culture, _lcid in desktop_web_build.WIX_CULTURES:
            self.assertTrue((wix_dir / f"{culture}.wxl").is_file())
        for xml_path in sorted(wix_dir.glob("*.wx[sl]")):
            if not xml_path.name.startswith("."):
                ET.parse(xml_path)

    def test_repack_ulmo_dmg_coalesces_adjacent_chunks_losslessly(self):
        block = bytes((i * 131 + (i >> 5)) & 0xFF for i in range(64 * 1024))
        p1, p2, p3 = block, block, block[::-1]
        c1, c2, c3 = (lzma.compress(p, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE, preset=6) for p in (p1, p2, p3))
        base_off = 16
        data_fork = b"\x00" * base_off + c1 + c2 + c3
        header = bytearray(200)
        header[0:4] = b"mish"
        struct.pack_into(">I", header, 4, 1)
        struct.pack_into(">Q", header, 24, base_off)
        chunks = [
            (0x80000008, 0, 0, len(p1) // 512, 0, len(c1)),
            (0x80000008, 0, len(p1) // 512, len(p2) // 512, len(c1), len(c2)),
            (0x80000008, 0, (len(p1) + len(p2)) // 512, len(p3) // 512, len(c1) + len(c2), len(c3)),
            (0xFFFFFFFF, 0, (len(p1) + len(p2) + len(p3)) // 512, 0, 0, 0),
        ]
        blkx = bytes(header) + struct.pack(">I", len(chunks)) + b"".join(struct.pack(">IIQQQQ", *c) for c in chunks)
        xml = plistlib.dumps({"resource-fork": {"blkx": [{"Name": "disk image", "Data": blkx}]}}, fmt=plistlib.FMT_XML)
        koly = bytearray(512)
        koly[0:4] = b"koly"
        struct.pack_into(">QQ", koly, 24, 0, len(data_fork))
        struct.pack_into(">III", koly, 80, 2, 32, zlib.crc32(data_fork) & 0xFFFFFFFF)
        struct.pack_into(">QQ", koly, 216, len(data_fork), len(xml))
        with tempfile.TemporaryDirectory() as work:
            src, dst = Path(work) / "in.dmg", Path(work) / "out.dmg"
            src.write_bytes(data_fork + xml + bytes(koly))
            self.assertTrue(desktop_web_build.repack_ulmo_dmg(src, dst, max_sectors=256))
            out = dst.read_bytes()
            out_koly = out[-512:]
            self.assertEqual(out_koly[:4], b"koly")
            x_off, x_len = struct.unpack(">QQ", out_koly[216:232])
            self.assertEqual(struct.unpack(">I", out_koly[88:92])[0], zlib.crc32(out[:x_off]) & 0xFFFFFFFF)
            out_blkx = plistlib.loads(out[x_off:x_off + x_len])["resource-fork"]["blkx"][0]["Data"]
            self.assertEqual(struct.unpack(">Q", out_blkx[24:32])[0], 0)
            out_count = struct.unpack(">I", out_blkx[200:204])[0]
            self.assertEqual(out_count, 3)
            rebuilt = b""
            for i in range(out_count - 1):
                kind, _, _, _, co, cl = struct.unpack(">IIQQQQ", out_blkx[204 + i * 40:204 + (i + 1) * 40])
                self.assertEqual(kind, 0x80000008)
                rebuilt += lzma.decompress(out[co:co + cl])
            self.assertEqual(rebuilt, p1 + p2 + p3)
            self.assertLess(len(out), src.stat().st_size)
            bad_chunks = [(0x80000009, 0, 0, 1, 0, 16), (0xFFFFFFFF, 0, 1, 0, 0, 0)]
            bad_blkx = (bytes(header) + struct.pack(">I", len(bad_chunks))
                        + b"".join(struct.pack(">IIQQQQ", *c) for c in bad_chunks))
            bad_xml = plistlib.dumps({"resource-fork": {"blkx": [{"Name": "disk image", "Data": bad_blkx}]}},
                                     fmt=plistlib.FMT_XML)
            bad_fork = b"\x00" * 32
            bad_koly = bytearray(512)
            bad_koly[0:4] = b"koly"
            struct.pack_into(">QQ", bad_koly, 24, 0, len(bad_fork))
            struct.pack_into(">QQ", bad_koly, 216, len(bad_fork), len(bad_xml))
            bad_src = Path(work) / "bad.dmg"
            bad_src.write_bytes(bad_fork + bad_xml + bytes(bad_koly))
            self.assertFalse(desktop_web_build.repack_ulmo_dmg(bad_src, Path(work) / "bad-out.dmg"))

    def test_linux_packages_are_named_by_the_slug(self):
        app, program, packages = layout("linux/amd64", "2.3.2")
        self.assertEqual((app, program), ("markitai-desktop", "bin/markitai"))
        self.assertEqual(packages, {"markitai_2.3.2_amd64.deb", "markitai-2.3.2-linux-amd64.tar.gz",
                                    "install.sh", "PKGBUILD", "markitai-256x256.png", "markitai-512x512.png"})
        check_artifacts([app, *packages])
        self.assertIn("markitai_2.4.0~rc.1_amd64.deb", layout("linux/amd64", "2.4.0-rc.1")[2])

    def test_the_windows_installer_is_named_by_the_slug(self):
        app, program, packages = layout("windows/amd64", "2.3.2")
        self.assertEqual((app, program), ("Markitai.exe", "bin/markitai.exe"))
        self.assertEqual(packages, {"markitai-2.3.2-amd64.msi"})
        check_artifacts([app, *packages])


def read_tar(data):
    """name -> (mode, bytes, or None for a directory, or a link target str) of a .tar.gz or .tar.xz."""
    mode = "r:xz" if data.startswith(b"\xfd7zXZ\x00") else "r:gz"
    with tarfile.open(fileobj=io.BytesIO(data), mode=mode) as bundle:
        return {member.name: (member.mode, bundle.extractfile(member).read() if member.isfile()
                              else member.linkname if member.issym() else None) for member in bundle.getmembers()}


def tar_flags(data):
    """The type flag of each header of a .tar.gz or .tar.xz, those of long names and extended headers among them."""
    raw = lzma.decompress(data) if data.startswith(b"\xfd7zXZ\x00") else gzip.decompress(data)
    at, flags = 0, []
    while raw[at:at + 512].strip(b"\0"):
        flags.append(raw[at + 156:at + 157].decode("ascii"))
        at += 512 + -(-int(raw[at + 124:at + 136].rstrip(b"\0 ") or b"0", 8) // 512) * 512
    return flags


def entry_keys(text):
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


# A file of the markitai archive's attribution, past 100 characters even without the Debian package's
# ./opt/markitai/, as the attribution's longest are: a tar header's name field does not hold it.
LONG_NAME = "licenses/markitai/licenses/upstream/local-evidence/wasm-bindgen-macro-support-0.2.100/src/Cargo.toml.orig"


class WindowsPackageTests(unittest.TestCase):
    def setUp(self):
        bounded_run.watch(self)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.repo = Checkout(directory.name)
        shutil.copyfile(ROOT / "desktop/icon.png", self.repo.root / "desktop/icon.png")
        shutil.copytree(ROOT / APP_DIR / "windows" / "wix", self.repo.root / APP_DIR / "windows" / "wix")
        self.repo.resources.mkdir()
        (self.repo.resources / STAMP).write_text(
            json.dumps({"version": VERSION, "platform": "windows/amd64",
                        "handshake": desktop_web_build.HANDSHAKE_PROTOCOL}),
            encoding="utf-8",
        )
        cli = self.repo.resources / "windows-amd64/bin/markitai.exe"
        cli.parent.mkdir(parents=True)
        cli.write_bytes(b"MZ")
        cli.chmod(0o755)
        lic = self.repo.resources / "licenses/markitai/LICENSE"
        lic.parent.mkdir(parents=True)
        lic.write_bytes(b"MIT")
        sub = self.repo.resources / "licenses/markitai/vendor/web/preact-LICENSE"
        sub.parent.mkdir(parents=True)
        sub.write_bytes(b"preact")

    def test_generate_licenses_wxs_has_deterministic_guids_and_valid_xml(self):
        wxs1 = self.directory / "lic1.wxs"
        wxs2 = self.directory / "lic2.wxs"
        desktop_web_build.generate_licenses_wxs(self.repo.resources / "licenses", wxs1)
        desktop_web_build.generate_licenses_wxs(self.repo.resources / "licenses", wxs2)
        text = wxs1.read_text(encoding="utf-8")
        self.assertEqual(text, wxs2.read_text(encoding="utf-8"))
        ET.fromstring(text)
        self.assertNotIn('Guid="*"', text)
        self.assertIn('Id="LicensesGroup"', text)
        self.assertIn('Id="RmLicensesRoot"', text)
        self.assertIn('KeyPath="yes"', text)

    def test_license_to_rtf_escapes_unicode_for_all_msi_code_pages(self):
        sample = "A \\ {B} — C\tD\nfoo—bar © 中文 🎉\n"
        rtf = desktop_web_build.license_to_rtf(sample)
        self.assertTrue(rtf.isascii(), "License.rtf must be pure 7-bit ASCII for WiX CP932/CP936/CP1252 builds")
        for cp in ("ascii", "cp1252", "cp936", "cp932"):
            rtf.encode(cp)
        self.assertIn("\\uc1", rtf)
        self.assertIn("\\\\ \\{B\\} \\u8212? C\\tab D\\par", rtf)
        self.assertIn("foo\\u8212?bar \\u169? \\u20013?\\u25991? \\u-10180?\\u-8311?\\par", rtf)

        repo_rtf = desktop_web_build.license_to_rtf((ROOT / "LICENSE").read_text(encoding="utf-8"))
        self.assertTrue(repo_rtf.isascii())
        for cp in ("ascii", "cp1252", "cp936", "cp932"):
            repo_rtf.encode(cp)

    def test_windows_release_and_e2e_build_layout(self):
        wix_calls = []
        transform_calls = []

        def fake_run_cmd(cmd, cwd=None, environment=None):
            if cmd and str(cmd[0]) == "cl":
                fe = next(part for part in cmd if str(part).startswith("/Fe:"))
                exe = Path(fe[4:])
                exe.write_bytes(b"MZ-APP")
                exe.chmod(0o755)
            elif cmd and str(cmd[0]) == "wix":
                wix_calls.append(cmd)
                out_msi = Path(cmd[cmd.index("-o") + 1])
                out_msi.write_bytes(b"MSI-" + cmd[cmd.index("-culture") + 1].encode())

        def fake_embed(base_msi, transforms, arch="x64"):
            transform_calls.append((base_msi.name, [lcid for lcid, _, _ in transforms], arch))

        with mock.patch.object(desktop_web_build, "msvc_environment", return_value={}), \
             mock.patch.object(desktop_web_build, "find_wix", return_value="wix"), \
             mock.patch.object(desktop_web_build, "run_cmd", side_effect=fake_run_cmd), \
             mock.patch.object(desktop_web_build, "embed_msi_transforms", side_effect=fake_embed), \
             contextlib.redirect_stdout(io.StringIO()):
            rel_out = build("windows/amd64", e2e=False, root=self.repo.root)
            e2e_out = build("windows/amd64", e2e=True, root=self.repo.root)

        self.assertEqual(sorted(p.name for p in rel_out.iterdir()),
                         ["Markitai.exe", "bin", "licenses", f"markitai-{VERSION}-amd64.msi"])
        self.assertEqual(len(wix_calls), 3)
        self.assertEqual([c[c.index("-culture") + 1] for c in wix_calls], ["en-US", "zh-CN", "ja-JP"])
        self.assertEqual(transform_calls, [(f"markitai-{VERSION}-amd64.msi", ["2052", "1041"], "x64")])
        self.assertEqual(sorted(p.name for p in e2e_out.iterdir()), ["Markitai.exe", "bin", "licenses"])


class LinuxPackageTests(unittest.TestCase):
    def setUp(self):
        bounded_run.watch(self)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.repo = Checkout(directory.name)
        shutil.copyfile(ROOT / "desktop/icon.png", self.repo.root / "desktop/icon.png")
        self.repo.resources.mkdir()
        (self.repo.resources / STAMP).write_text(
            json.dumps({"version": VERSION, "platform": "linux/amd64",
                        "handshake": desktop_web_build.HANDSHAKE_PROTOCOL}),
            encoding="utf-8",
        )
        cli = self.repo.resources / "linux-amd64/bin/markitai"
        cli.parent.mkdir(parents=True)
        cli.write_bytes(b"#!/bin/sh\n")
        cli.chmod(0o755)
        lic = self.repo.resources / "licenses/markitai/LICENSE"
        lic.parent.mkdir(parents=True)
        lic.write_bytes(b"MIT")
        long_file = self.repo.resources / LONG_NAME
        long_file.parent.mkdir(parents=True)
        long_file.write_bytes(b"[package]")

    def build(self, e2e=False):
        def fake_run_cmd(cmd, cwd=None, environment=None):
            if cmd and str(cmd[0]) == "strip":
                return
            out_idx = cmd.index("-o") + 1
            out_bin = Path(cmd[out_idx])
            out_bin.write_bytes(b"\x7fELF")
            out_bin.chmod(0o755)

        with mock.patch.object(desktop_web_build, "run_cmd", side_effect=fake_run_cmd), \
             contextlib.redirect_stdout(io.StringIO()):
            return build("linux/amd64", e2e, root=self.repo.root)

    def assert_entry(self, data, run):
        keys = entry_keys(data.decode("utf-8"))
        self.assertEqual((keys["Name"], keys["Comment"], keys["Categories"]),
                         ("Markitai", "Convert documents and web pages to Markdown", "Office;Utility;"))
        for key, value in ENTRY_KEYS.items():
            self.assertEqual(keys[key], value, key)
        self.assertEqual((keys["StartupWMClass"], keys["Exec"], keys["Icon"]),
                         ("dev.markitai.app", run, "markitai"))

    def test_every_package_installs_the_finished_entry_as_the_app_id(self):
        out = self.build()
        self.assert_entry((out / "markitai.desktop").read_bytes(), "markitai-desktop")

        # Icons are valid downscaled PNGs at 256x256 and 512x512.
        for size in (256, 512):
            raw = (out / f"markitai-{size}x{size}.png").read_bytes()
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
            w, h = int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
            self.assertEqual((w, h), (size, size))

        archive = (out / f"markitai-{VERSION}-linux-amd64.tar.gz").read_bytes()
        files = read_tar(archive)
        self.assert_entry(files["markitai.desktop"][1], "markitai-desktop")
        self.assertEqual(files["markitai-desktop"], (0o755, b"\x7fELF"))
        self.assertEqual(files["bin/markitai"], (0o755, b"#!/bin/sh\n"))
        self.assertEqual(files["licenses/markitai"], (0o755, None))
        self.assertNotIn("licenses/go", files)

        script = (out / "install.sh").read_text(encoding="utf-8")
        self.assertIn('desktop_file="$data_home/applications/dev.markitai.app.desktop"', script)
        self.assertIn("cmd_name='markitai-desktop'", script)

        pkgbuild = (out / "PKGBUILD").read_text(encoding="utf-8")
        self.assertIn("pkgname='markitai'", pkgbuild)
        self.assertIn(f"sha256sums=('{hashlib.sha256(archive).hexdigest()}' ", pkgbuild)
        self.assertIn("license=('LicenseRef-MITNC-1.0')", pkgbuild)
        self.assertIn('\tln -s ../../../opt/markitai/licenses "$pkgdir"/usr/share/licenses/markitai\n',
                      pkgbuild)
        self.assertIn('\tln -s ../../opt/markitai/markitai-desktop "$pkgdir"/usr/bin/markitai-desktop\n',
                      pkgbuild)
        self.assertNotIn('/usr/bin/markitai\n', pkgbuild)
        inline = pkgbuild.split("printf '%s' '")[1].split("' |\n")[0]
        self.assert_entry(inline.encode(), "/opt/markitai/markitai-desktop")
        self.assertIn('install -Dm644 /dev/stdin "$pkgdir"/usr/share/applications/dev.markitai.app.desktop\n', pkgbuild)
        self.assertNotIn("applications/markitai.desktop", pkgbuild)

        members = read_ar((out / f"markitai_{VERSION}_amd64.deb").read_bytes(), "deb")
        self.assertEqual([header[:16].strip() for header, _ in members],
                         [b"debian-binary", b"control.tar.gz", b"data.tar.xz"])
        control, data = read_tar(members[1][1]), read_tar(members[2][1])
        self.assertNotIn("./usr/share/applications/markitai.desktop", data)
        self.assertNotIn("./usr/bin/markitai", data)
        self.assert_entry(data["./usr/share/applications/dev.markitai.app.desktop"][1],
                          "/opt/markitai/markitai-desktop")
        self.assertEqual(data["./usr/bin/markitai-desktop"], (0o777, "../../opt/markitai/markitai-desktop"))
        listed = dict(reversed(line.split("  ", 1)) for line in control["./md5sums"][1].decode().splitlines())
        self.assertEqual(listed, {name[2:]: hashlib.md5(body).hexdigest() for name, (_, body) in data.items()
                                  if isinstance(body, bytes)})
        fields = control["./control"][1].decode()
        self.assertIn("Package: markitai\n", fields)
        self.assertIn("Maintainer: Ynewtime <27655771+Ynewtime@users.noreply.github.com>\n", fields)
        self.assertIn("Depends: libgtk-3-0 | libgtk-3-0t64, libwebkit2gtk-4.1-0\nRecommends: librsvg2-common\n"
                      "Section: utils\n", fields)
        description = fields.split("Description: Convert documents and web pages to Markdown\n")[1]
        self.assertTrue(all(line.startswith(" ") and len(line) <= 80 for line in description.splitlines()))
        self.assertEqual(" ".join(line.strip() for line in description.splitlines()), DEB_DESCRIPTION)
        self.assertTrue(DEB_DESCRIPTION.startswith("Markitai "))

    def test_the_debian_package_keeps_long_names_as_dpkg_reads_them(self):
        out = self.build()
        members = read_ar((out / f"markitai_{VERSION}_amd64.deb").read_bytes(), "deb")
        installed = "./opt/markitai/" + LONG_NAME
        self.assertGreater(len(installed), 100)
        for _, body in members[1:]:
            self.assertLessEqual(set(tar_flags(body)), {"0", "2", "5", "L", "K"})
        self.assertIn("L", tar_flags(members[2][1]))
        self.assertEqual(read_tar(members[2][1])[installed], (0o644, b"[package]"))
        archive = (out / f"markitai-{VERSION}-linux-amd64.tar.gz").read_bytes()
        self.assertEqual(read_tar(archive)[LONG_NAME], (0o644, b"[package]"))
        self.assertLessEqual(set(tar_flags(archive)), {"0", "2", "5", "L", "K"})
        self.assertIn("L", tar_flags(archive))

    def test_walk_tree_entries_respects_explicit_executables_on_windows(self):
        tree = self.directory / "walk_tree"
        (tree / "bin").mkdir(parents=True)
        (tree / "licenses").mkdir(parents=True)
        app_bin = tree / "markitai-desktop"
        cli_bin = tree / "bin/markitai"
        regular = tree / "licenses/LICENSE"
        script = tree / "extra-exec"
        app_bin.write_bytes(b"\x7fELF")
        cli_bin.write_bytes(b"#!/bin/sh\n")
        regular.write_bytes(b"MIT")
        script.write_bytes(b"#!/bin/sh\n")
        if os.name != "nt":
            app_bin.chmod(0o644)
            cli_bin.chmod(0o644)
            regular.chmod(0o644)
            script.chmod(0o755)

        with mock.patch.object(desktop_web_build, "os", types.SimpleNamespace(name="nt")):
            entries = {
                name: (mode, body)
                for name, mode, body in desktop_web_build._walk_tree_entries(
                    tree, executables={"markitai-desktop", "bin/markitai"}
                )
            }
            default_entries = {
                name: mode
                for name, mode, _ in desktop_web_build._walk_tree_entries(tree)
            }
        self.assertEqual(entries["bin"], (0o755, None))
        self.assertEqual(entries["markitai-desktop"], (0o755, b"\x7fELF"))
        self.assertEqual(entries["bin/markitai"], (0o755, b"#!/bin/sh\n"))
        self.assertEqual(entries["licenses/LICENSE"], (0o644, b"MIT"))
        self.assertEqual(entries["extra-exec"], (0o644, b"#!/bin/sh\n"))
        self.assertEqual(default_entries["markitai-desktop"], 0o644)
        self.assertEqual(default_entries["licenses/LICENSE"], 0o644)

        if os.name != "nt":
            posix_entries = {
                name: mode
                for name, mode, _ in desktop_web_build._walk_tree_entries(
                    tree, executables={"markitai-desktop"}
                )
            }
            self.assertEqual(posix_entries["markitai-desktop"], 0o755)
            self.assertEqual(posix_entries["extra-exec"], 0o755)
            self.assertEqual(posix_entries["licenses/LICENSE"], 0o644)

    def test_the_e2e_build_keeps_the_app_and_no_package(self):
        out = self.build(e2e=True)
        self.assertEqual(out, self.repo.root / APP_DIR / "build/e2e/linux-amd64")
        self.assertEqual(sorted(path.name for path in out.iterdir()),
                         ["bin", "licenses", "markitai-desktop", "markitai.desktop", "markitai.png"])
        self.assertTrue((out / "bin/markitai").is_file())

    def test_invalid_maintainer_fails(self):
        config = json.loads((self.repo.root / APP_DIR / APP_CONFIG).read_text(encoding="utf-8"))
        config["linux"]["maintainer"] = "Markitai"
        (self.repo.root / APP_DIR / APP_CONFIG).write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "Maintainer is not 'Name <email>'|maintainer is not 'Name <email>'"):
            self.build()

    def test_install_sh_never_shadows_or_removes_user_cli_markitai(self):
        if os.name == "nt" or not shutil.which("sh"):
            self.skipTest("install.sh runs on Linux; this needs a POSIX sh")
        script = self.build() / "install.sh"
        home = self.directory / "home-cli-safe"
        user_bin = home / ".local/bin"
        user_bin.mkdir(parents=True)
        cli = user_bin / "markitai"
        cli.write_text("#!/bin/sh\necho user-cli\n", encoding="utf-8")
        cli.chmod(0o755)
        environment = {"PATH": os.environ["PATH"], "HOME": str(home), "MARKITAI_HOME": str(home / ".markitai")}
        res = bounded_run.run(["sh", str(script)], env=environment, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue((user_bin / "markitai-desktop").is_symlink())
        self.assertEqual(cli.read_text(encoding="utf-8"), "#!/bin/sh\necho user-cli\n")
        self.assertFalse(cli.is_symlink())
        res = bounded_run.run(["sh", str(script), "--uninstall"], env=environment, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertFalse((user_bin / "markitai-desktop").exists())
        self.assertTrue(cli.is_file())
        self.assertEqual(cli.read_text(encoding="utf-8"), "#!/bin/sh\necho user-cli\n")

    def test_install_sh_preserves_existing_app_on_corrupt_or_incomplete_archive(self):
        if os.name == "nt" or not shutil.which("sh"):
            self.skipTest("install.sh runs on Linux; this needs a POSIX sh")
        out = self.build()
        script = out / "install.sh"
        archive = next(out.glob("*.tar.gz"))
        home = self.directory / "home-atomic"
        environment = {"PATH": os.environ["PATH"], "HOME": str(home), "MARKITAI_HOME": str(home / ".markitai")}
        res = bounded_run.run(["sh", str(script)], env=environment, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        app_dir = home / ".local/markitai.app"
        marker = app_dir / "existing-marker"
        marker.write_text("previous-install", encoding="utf-8")

        archive.write_bytes(b"not a valid gzip archive")
        bad = bounded_run.run(["sh", str(script)], env=environment, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertEqual(marker.read_text(encoding="utf-8"), "previous-install")
        self.assertEqual(list((home / ".local").glob("markitai.app.new.*")), [])
        self.assertEqual(list((home / ".local").glob("markitai.app.old.*")), [])

        with tarfile.open(archive, "w:gz") as tf:
            info = tarfile.TarInfo("README.txt")
            data = b"incomplete\n"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        missing = bounded_run.run(["sh", str(script)], env=environment, text=True)
        self.assertNotEqual(missing.returncode, 0)
        self.assertEqual(marker.read_text(encoding="utf-8"), "previous-install")
        self.assertEqual(list((home / ".local").glob("markitai.app.new.*")), [])
        self.assertEqual(list((home / ".local").glob("markitai.app.old.*")), [])

    def test_uninstall_removes_the_mime_cache_it_leaves_with_no_type(self):
        if os.name == "nt" or not shutil.which("sh"):
            self.skipTest("install.sh runs on Linux; this needs a POSIX sh")
        script = self.build() / "install.sh"
        tools = self.directory / "tools"
        tools.mkdir()
        (tools / "update-desktop-database").write_text(
            "#!/bin/sh\n{ echo '[MIME Cache]'; grep -l '^MimeType=' \"$1\"/*.desktop 2>/dev/null"
            " | sed 's|.*/|text/plain=|'; } >\"$1/mimeinfo.cache\"\n", encoding="utf-8")
        (tools / "update-desktop-database").chmod(0o755)
        for other in ["", "MimeType=text/plain;\n"]:
            with self.subTest(other_entry=bool(other)):
                home = self.directory / f"home{len(other)}"
                app = home / ".local/markitai.app"
                applications = home / ".local/share/applications"
                app.mkdir(parents=True)
                applications.mkdir(parents=True)
                (applications / "dev.markitai.app.desktop").write_text(
                    f'Exec="{app}/markitai-desktop"\n', encoding="utf-8")
                (applications / "other.desktop").write_text(f"[Desktop Entry]\n{other}", encoding="utf-8")
                (applications / "mimeinfo.cache").write_text("[MIME Cache]\n", encoding="utf-8")
                environment = {"PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "HOME": str(home),
                               "MARKITAI_HOME": str(home / ".markitai")}
                result = bounded_run.run(["sh", str(script), "--uninstall"], env=environment, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(app.exists())
                self.assertEqual(sorted(path.name for path in applications.iterdir()),
                                 ["mimeinfo.cache", "other.desktop"] if other else ["other.desktop"])


class MacosSigningTests(unittest.TestCase):
    def test_macos_sign_identity_resolution_and_e2e_isolation(self):
        self.assertEqual(desktop_web_build.macos_sign_identity(env={}), "-")
        self.assertEqual(desktop_web_build.macos_sign_identity(env={"MARKITAI_MACOS_SIGN_IDENTITY": "  "}), "-")
        self.assertEqual(
            desktop_web_build.macos_sign_identity(env={"MARKITAI_MACOS_SIGN_IDENTITY": "Markitai Local Dev"}),
            "Markitai Local Dev",
        )
        self.assertEqual(
            desktop_web_build.macos_sign_identity(
                "Developer ID Application: Example (TEAM123456)",
                env={"MARKITAI_MACOS_SIGN_IDENTITY": "Markitai Local Dev"},
            ),
            "Developer ID Application: Example (TEAM123456)",
        )
        # E2E builds always stay ad-hoc regardless of caller env or CLI flags.
        self.assertEqual(
            desktop_web_build.macos_sign_identity(
                "Markitai Local Dev",
                e2e=True,
                env={"MARKITAI_MACOS_SIGN_IDENTITY": "Developer ID Application: Example (TEAM123456)"},
            ),
            "-",
        )

    def test_macos_codesign_command_shapes(self):
        self.assertEqual(
            desktop_web_build.macos_codesign_command("/tmp/markitai", "-"),
            ["codesign", "--force", "--sign", "-", "/tmp/markitai"],
        )
        self.assertEqual(
            desktop_web_build.macos_codesign_command("/tmp/Markitai.app", "-", is_bundle=True),
            ["codesign", "--force", "--deep", "--sign", "-", "/tmp/Markitai.app"],
        )
        self.assertEqual(
            desktop_web_build.macos_codesign_command("/tmp/Markitai.app", "Markitai Local Dev", is_bundle=True),
            ["codesign", "--force", "--deep", "--sign", "Markitai Local Dev", "/tmp/Markitai.app"],
        )
        dev_id = "Developer ID Application: Example (TEAM123456)"
        self.assertEqual(
            desktop_web_build.macos_codesign_command("/tmp/markitai", dev_id),
            ["codesign", "--force", "--options", "runtime", "--timestamp", "--sign", dev_id, "/tmp/markitai"],
        )
        self.assertEqual(
            desktop_web_build.macos_codesign_command("/tmp/Markitai.app", dev_id, is_bundle=True),
            ["codesign", "--force", "--options", "runtime", "--timestamp", "--sign", dev_id, "/tmp/Markitai.app"],
        )
        self.assertEqual(
            desktop_web_build.macos_codesign_command("/tmp/markitai.dmg", dev_id, is_dmg=True),
            ["codesign", "--force", "--timestamp", "--sign", dev_id, "/tmp/markitai.dmg"],
        )


if __name__ == "__main__":
    unittest.main()
