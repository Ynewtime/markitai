from pathlib import Path
import contextlib
import inspect
import io
import json
import os
import re
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from unittest import mock
from unittest.mock import patch

import bounded_run
import ci_packages
import package_cli_target
import release_build
from desktop_web_build import PLATFORMS, SHIPPED, layout as desktop_layout
from release_build import (TARGETS, archive_name, check_build_host, check_macos_extension, check_versions,
                           desktop_assets, expected_assets, extract_release_archive,
                           github_anchor, glibc_requirement, python_version, release_body, release_notes,
                           server_errors, write_sums)

ROOT = Path(__file__).resolve().parents[1]


def tar_with(path, members):
    """members: (name, kind, mode, payload-or-linkname)."""
    with tarfile.open(path, "w:gz", compresslevel=1) as bundle:
        for name, kind, mode, value in members:
            info = tarfile.TarInfo(name)
            info.mode = mode
            if kind == "link":
                info.type = tarfile.SYMTYPE
                info.linkname = value
                bundle.addfile(info)
            else:
                info.size = len(value)
                bundle.addfile(info, io.BytesIO(value))


GOOD = [("markitai", "file", 0o755, b"\x7fELF"),
        ("markitai-mcp", "link", 0o777, "markitai"), ("LICENSE", "file", 0o644, b"MIT"),
        ("NOTICE", "file", 0o644, b"n"), ("licenses/x/LICENSE", "file", 0o644, b"x")]


class VersionTests(unittest.TestCase):
    def test_python_versions(self):
        self.assertEqual(python_version("2.0.0"), "2.0.0")
        self.assertEqual(python_version("2.0.0-dev"), "2.0.0.dev0")
        self.assertEqual(python_version("2.0.0-rc.1"), "2.0.0rc1")
        self.assertEqual(python_version("2.1.0-beta.2"), "2.1.0b2")
        with self.assertRaises(ValueError):
            python_version("2.0")

    def test_repository_versions_agree(self):
        result = check_versions(ROOT)
        self.assertEqual(result["python_version"], python_version(result["version"]))
        with self.assertRaises(SystemExit):
            check_versions(ROOT, tag="v0.0.1")

    def test_server_json_names_the_pypi_package(self):
        server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
        self.assertEqual(server_errors(server), [])
        self.assertEqual(server_errors(server, server["version"]), [])
        self.assertTrue(server_errors(server, "9.9.9"))
        arguments = server["packages"][0]["runtimeArguments"]
        self.assertIn({"--from": f"markitai=={server['version']}"},
                      [{item["name"]: item["value"]} for item in arguments])
        # A stale --from pin must be rejected even when top-level versions match.
        stale = json.loads(json.dumps(server))
        for item in stale["packages"][0]["runtimeArguments"]:
            if item.get("name") == "--from":
                item["value"] = "markitai==0.0.1"
        self.assertTrue(server_errors(stale, server["version"]))


class NotesTests(unittest.TestCase):
    def test_section_until_next_version(self):
        changelog = "# Changelog\n\n## [2.0.0] - 2026-11-01\n\n### Added\n- a\n\n## [1.2.0]\n- old\n"
        self.assertEqual(release_notes(changelog, "2.0.0"), "### Added\n- a\n")

    def test_missing_or_empty_section_fails(self):
        with self.assertRaises(SystemExit):
            release_notes("# Changelog\n\n## [2.0.1]\n- x\n", "2.0.0")
        with self.assertRaises(SystemExit):
            release_notes("# Changelog\n\n## [2.0.0]\n\n## [1.0.0]\n- x\n", "2.0.0")
        with self.assertRaises(SystemExit):
            release_notes("## [2.0.0-rc.1]\n- x\n", "2.0.0")

    def test_anchor_matches_github(self):
        self.assertEqual(github_anchor("## [2.0.0] - 2026-11-01"), "200---2026-11-01")
        self.assertEqual(github_anchor("## [2.0.0-rc.1]"), "200-rc1")

    def test_body_links_the_full_changelog(self):
        changelog = "# Changelog\n\n## [2.0.0] - 2026-11-01\n\n### Added\n- a\n"
        body = release_body(changelog, "2.0.0", "owner/repo")
        self.assertTrue(body.startswith("### Added\n- a\n"))
        self.assertIn("(https://github.com/owner/repo/blob/v2.0.0/CHANGELOG.md#200---2026-11-01)", body)
        self.assertIn("(https://github.com/owner/repo/blob/v2.0.0/CHANGELOG.zh.md#200---2026-11-01)", body)

    def test_the_chinese_body_links_the_chinese_changelog_first(self):
        changelog = "# 更新日志\n\n## [2.0.0] - 2026-11-01\n\n表格更快。\n\n### 新增\n- 一\n"
        body = release_body(changelog, "2.0.0", "owner/repo", zh=True)
        self.assertTrue(body.startswith("表格更快。\n"))
        self.assertIn("完整更新日志：[CHANGELOG.zh.md](https://github.com/owner/repo/blob/v2.0.0/CHANGELOG.zh.md#200---2026-11-01)", body)
        self.assertIn("[English](https://github.com/owner/repo/blob/v2.0.0/CHANGELOG.md#200---2026-11-01)", body)
        with self.assertRaises(release_build.MissingNotes) as missing:
            release_body("# 更新日志\n", "2.0.0", zh=True)
        self.assertIn("CHANGELOG.zh.md", str(missing.exception))

    def test_a_long_section_is_represented_by_its_lead(self):
        items = "".join(f"- change {index} " + "x" * 200 + "\n" for index in range(600))
        long = f"## [2.0.0] - 2026-11-01\n\nThe summary.\n\n### Added\n{items}"
        body = release_body(long, "2.0.0")
        self.assertTrue(body.startswith("The summary.\n"))
        self.assertNotIn("change 1 ", body)
        self.assertIn("CHANGELOG.md#200---2026-11-01", body)
        self.assertLess(len(body), release_build.NOTES_LIMIT)
        # Without a lead, or with one over the limit, the notes fail before the tag's Release.
        for text in [f"## [2.0.0]\n\n### Added\n{items}", f"## [2.0.0]\n\n{items}"]:
            with self.assertRaises(SystemExit) as raised:
                release_body(text, "2.0.0")
            self.assertNotIsInstance(raised.exception, release_build.MissingNotes)
            self.assertIn("summary", str(raised.exception))
        self.assertLess(release_build.NOTES_LIMIT, 125_000)

    def test_notes_command_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "notes.md"
            self.assertEqual(release_build.main(["notes", "--version", "0.0.1", "--output", str(output)]),
                             release_build.NO_NOTES)
            self.assertFalse(output.exists())


class PrepareVersionTests(unittest.TestCase):
    def setUp(self):
        bounded_run.watch(self)

    def copy(self, directory):
        root = Path(directory)
        for name in ["Cargo.toml", "bindings/python/pyproject.toml", "bindings/python/README.md",
                     "bindings/node/package.json", "desktop/native/app.json",
                     "server.json"]:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes((ROOT / name).read_bytes())
        (root / "docs").mkdir()
        old = release_build.workspace_version((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
        (root / "docs/guide.md").write_text(f"This is {old}.\n", encoding="utf-8")
        (root / "docs/numbers.md").write_text(f"1{old}.4 and 1{old}\n", encoding="utf-8")
        (root / "Cargo.lock").write_text(f'version = "{old}"\n', encoding="utf-8")
        (root / "vendor/crate").mkdir(parents=True)
        (root / "vendor/crate/Cargo.toml").write_text(f'version = "{old}"\n', encoding="utf-8")
        (root / "scripts").mkdir()
        (root / "scripts/test_x.py").write_text(f"'{old}'\n", encoding="utf-8")
        bounded_run.run(["git", "init", "-q"], cwd=root, check=True)
        bounded_run.run(["git", "add", "-A"], cwd=root, check=True)
        return root, old

    def test_sets_every_manifest_and_lists_what_still_names_the_old_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root, old = self.copy(directory)
            # Preflight catches stale version strings in non-manifest files before mutating anything.
            with contextlib.redirect_stdout(io.StringIO()) as printed, self.assertRaises(SystemExit) as raised:
                release_build.prepare_version(root, "v9.8.7", run_cargo=False)
            self.assertIn("1 lines still name", str(raised.exception))
            self.assertEqual(printed.getvalue().strip(), f"docs/guide.md:1: {old}")
            self.assertEqual(release_build.workspace_version((root / "Cargo.toml").read_text(encoding="utf-8")), old)
            self.assertEqual(json.loads((root / "desktop/native/app.json").read_text(encoding="utf-8"))["version"], old)

            # Once stale references are updated, prepare_version updates every manifest cleanly.
            (root / "docs/guide.md").write_text("This is 9.8.7.\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                release_build.prepare_version(root, "v9.8.7", run_cargo=False)
            self.assertEqual(check_versions(root, "v9.8.7")["python_version"], "9.8.7")
            package = json.loads((root / "bindings/node/package.json").read_text(encoding="utf-8"))
            self.assertEqual(package["version"], "9.8.7")
            app = json.loads((root / "desktop/native/app.json").read_text(encoding="utf-8"))
            self.assertEqual(app["version"], "9.8.7")
            server = json.loads((root / "server.json").read_text(encoding="utf-8"))
            self.assertEqual((server["version"], server["packages"][0]["version"]), ("9.8.7", "9.8.7"))
            self.assertIn({"--from": "markitai==9.8.7"},
                          [{item["name"]: item["value"]} for item in server["packages"][0]["runtimeArguments"]])
            self.assertEqual(release_build.stale_versions(root, old), [])
            with self.assertRaises(SystemExit):
                release_build.prepare_version(root, "9.8.7", run_cargo=False)

    def test_stale_versions_exempts_benchmark_pages_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root, old = self.copy(directory)
            (root / "docs/zh").mkdir(parents=True, exist_ok=True)
            (root / "docs/html-benchmarks.md").write_text(f"Baseline: Markitai v{old}\n", encoding="utf-8")
            (root / "docs/zh/html-benchmarks.md").write_text(f"基线：Markitai v{old}\n", encoding="utf-8")
            (root / "docs/zh/guide.md").write_text(f"当前版本 {old}\n", encoding="utf-8")
            bounded_run.run(["git", "add", "-A"], cwd=root, check=True)
            self.assertEqual(
                release_build.stale_versions(root, old, exclude=release_build.PREPARED_VERSION_FILES),
                [f"docs/guide.md:1: {old}", f"docs/zh/guide.md:1: {old}"],
            )

    def test_markitai_desktop_must_carry_the_workspace_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root, old = self.copy(directory)
            app_json = root / "desktop/native/app.json"
            app_json.write_text(app_json.read_text(encoding="utf-8").replace(f'"version": "{old}"', '"version": "0.0.1"'),
                                encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, f"desktop/native/app.json says 0.0.1, Cargo.toml {old}"):
                check_versions(root)

    def test_node_binding_must_carry_the_workspace_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root, old = self.copy(directory)
            pkg_json = root / "bindings/node/package.json"
            pkg_json.write_text(pkg_json.read_text(encoding="utf-8").replace(f'"version": "{old}"', '"version": "0.0.1"'),
                                encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, f"bindings/node/package.json says 0.0.1, Cargo.toml {old}"):
                check_versions(root)

    def test_refuses_development_versions(self):
        with self.assertRaises(SystemExit):
            release_build.prepare_version(ROOT, "2.0.0-dev", run_cargo=False)
        with self.assertRaises(ValueError):
            release_build.set_versions(ROOT, "2.0")
        self.assertEqual(release_build.npm_version("2.0.0-dev"), "2.0.0-dev.0")
        self.assertEqual(release_build.npm_version("2.0.0-rc.1"), "2.0.0-rc.1")

    def test_prepare_version_rolls_back_on_malformed_manifest_cargo_or_postflight_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root, old = self.copy(directory)
            (root / "docs/guide.md").write_text("This is 9.8.7.\n", encoding="utf-8")
            help_snap = root / "crates/markitai-cli/tests/fixtures/help_en.txt"
            help_snap.parent.mkdir(parents=True, exist_ok=True)
            help_snap.write_text(f"markitai {old}\n", encoding="utf-8")
            bounded_run.run(["git", "add", "-A"], cwd=root, check=True)

            # 1. Postflight failure (stale help_en.txt when run_cargo=False) rolls back all manifests.
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "still name"):
                release_build.prepare_version(root, "v9.8.7", run_cargo=False)
            self.assertEqual(release_build.workspace_version((root / "Cargo.toml").read_text(encoding="utf-8")), old)
            self.assertEqual(json.loads((root / "desktop/native/app.json").read_text(encoding="utf-8"))["version"], old)

            # 2. Malformed server.json fails in memory before mutating Cargo.toml or any other manifest.
            help_snap.write_text("markitai 9.8.7\n", encoding="utf-8")
            orig_server = (root / "server.json").read_bytes()
            (root / "server.json").write_text("{broken json", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "invalid server.json"):
                release_build.prepare_version(root, "v9.8.7", run_cargo=False)
            self.assertEqual(release_build.workspace_version((root / "Cargo.toml").read_text(encoding="utf-8")), old)
            (root / "server.json").write_bytes(orig_server)

            # 3. Cargo failure rolls back both manifests and Cargo.lock.
            orig_lock = (root / "Cargo.lock").read_bytes()
            def failing_run(cmd, cwd=None, env=None):
                (root / "Cargo.lock").write_text('version = "9.8.7"\n', encoding="utf-8")
                raise subprocess.CalledProcessError(1, cmd)
            with mock.patch.object(release_build, "run", side_effect=failing_run), \
                 mock.patch.object(release_build.os, "name", "posix"):
                with self.assertRaises(subprocess.CalledProcessError):
                    release_build.prepare_version(root, "v9.8.7", run_cargo=True)
            self.assertEqual(release_build.workspace_version((root / "Cargo.toml").read_text(encoding="utf-8")), old)
            self.assertEqual((root / "Cargo.lock").read_bytes(), orig_lock)

            # 4. Windows host refuses run_cargo=True early without mutating any file.
            with mock.patch.object(release_build.os, "name", "nt"):
                with self.assertRaisesRegex(SystemExit, "requires macOS or Linux"):
                    release_build.prepare_version(root, "v9.8.7", run_cargo=True)
            self.assertEqual(release_build.workspace_version((root / "Cargo.toml").read_text(encoding="utf-8")), old)


class AssetTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(archive_name("2.0.0", "x86_64-unknown-linux-gnu"),
                         "markitai-cli-v2.0.0-x86_64-unknown-linux-gnu.tar.gz")
        self.assertEqual(archive_name("2.0.0", "aarch64-pc-windows-msvc"),
                         "markitai-cli-v2.0.0-aarch64-pc-windows-msvc.zip")
        assets = expected_assets("2.0.0")
        self.assertEqual(len(assets), 19)
        self.assertIn("RELEASE-NOTES.md", assets)
        self.assertIn("RELEASE-NOTES.zh.md", assets)
        self.assertIn("markitai-2.0.0-cp310-abi3-manylinux_2_28_aarch64.whl", assets)
        self.assertIn("markitai-2.0.0.tar.gz", assets)
        for pkg in ["markitai-2.0.0-arm64.dmg", "markitai-2.0.0-amd64.msi",
                    "markitai_2.0.0_amd64.deb", "markitai-2.0.0-linux-amd64.tar.gz"]:
            self.assertIn(pkg, assets)
        # Desktop asset names match desktop_web_build.layout for every shipped platform (installers only).
        for version in ("2.0.0", "2.4.0-rc.1"):
            from_layout = {
                name
                for platform in SHIPPED
                for name in desktop_layout(platform, version)[2]
                if name.endswith((".dmg", ".msi", ".deb", ".tar.gz"))
            }
            self.assertEqual(desktop_assets(version), from_layout)
        dual = expected_assets("2.0.0", include_xz=True)
        self.assertEqual(len(dual), 23)
        self.assertIn("markitai-cli-v2.0.0-aarch64-apple-darwin.tar.xz", dual)
        self.assertIn("markitai-cli-v2.0.0-x86_64-unknown-linux-gnu.tar.xz", dual)
        self.assertNotIn("markitai-cli-v2.0.0-x86_64-pc-windows-msvc.tar.xz", dual)

    def test_sums_require_the_release_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in expected_assets("2.0.0"):
                (folder / name).write_bytes(name.encode())
            with contextlib.redirect_stdout(io.StringIO()):
                write_sums(folder, "2.0.0")
            lines = (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 19)
            self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}  \S+", line) for line in lines))
            listed = {line.split("  ", 1)[1] for line in lines}
            self.assertTrue(desktop_assets("2.0.0").issubset(listed))
            # Missing a desktop installer fails sums.
            (folder / "markitai-2.0.0-arm64.dmg").unlink()
            with self.assertRaises(SystemExit):
                write_sums(folder, "2.0.0")
            (folder / "markitai-2.0.0-arm64.dmg").write_bytes(b"dmg")
            # Helper files from the desktop artifact (install.sh, PKGBUILD, etc.) must be rejected.
            (folder / "install.sh").write_text("#!/bin/sh\n")
            with self.assertRaises(SystemExit):
                write_sums(folder, "2.0.0")
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in expected_assets("2.0.0", include_xz=True):
                (folder / name).write_bytes(name.encode())
            with contextlib.redirect_stdout(io.StringIO()):
                write_sums(folder, "2.0.0", include_xz=True)
            lines = (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 23)

    def test_workflow_and_setup_scripts_use_the_release_targets(self):
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        for job in ["cli", "wheel"]:
            block = workflow.split(f"\n  {job}:\n", 1)[1].split("\n  # ", 1)[0]
            self.assertEqual(set(re.findall(r"target: ([\w-]+)", block)), set(TARGETS), job)
        shell = (ROOT / "scripts/install/setup.sh").read_text(encoding="utf-8")
        for target in TARGETS:
            if "windows" in target:
                continue
            arch, os_name = target.split("-", 1)
            self.assertTrue(f"_arch={arch}" in shell and f"_os={os_name}" in shell, target)
        powershell = (ROOT / "scripts/install/setup.ps1").read_text(encoding="utf-8")
        self.assertEqual(set(re.findall(r'"([\w]+-pc-windows-msvc)"', powershell)),
                         {target for target in TARGETS if "windows" in target})
        for text in [shell, powershell]:
            self.assertTrue("markitai-cli-v" in text and "markitai-v" in text and "SHA256SUMS" in text)

    def test_the_release_carries_its_notes_as_an_asset(self):
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        job = workflow.split("\n  github-release:", 1)[1].split("\n  pypi:", 1)[0]
        for line in ["cp notes/notes.md assets/RELEASE-NOTES.md", "cp notes/notes.zh.md assets/RELEASE-NOTES.zh.md"]:
            self.assertLess(job.index(line), job.index("release_build.py sums"))

    def test_pypi_gets_the_wheels_only(self):
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        job = workflow.split("\n  pypi:", 1)[1].split("\n  mcp-registry:", 1)[0]
        self.assertIn("pattern: wheel-*", job)
        self.assertNotIn("name: sdist", job)
        self.assertIn("markitai-2.0.0.tar.gz", expected_assets("2.0.0"))

    def test_a_published_release_deploys_the_website(self):
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        job = workflow.split("\n  website:\n", 1)[1]
        self.assertIn("needs: [prepare, github-release, pypi]", job)
        self.assertIn("if: needs.prepare.outputs.publish == 'true'", job)
        permissions = job.split("permissions:\n", 1)[1].split("\n    env:", 1)[0]
        self.assertEqual(permissions.split("#")[0].split(), ["actions:", "write"])
        self.assertIn("gh workflow run deploy-website.yml --ref main", job)
        deploy = (ROOT / ".github/workflows/deploy-website.yml").read_text(encoding="utf-8")
        self.assertIn("\n  workflow_dispatch:\n", deploy)
        self.assertIn("if: github.ref == 'refs/heads/main'", deploy)

    def test_container_images_match(self):
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        images = re.findall(r"image: '(quay\.io/pypa/manylinux_2_28_\w+@sha256:[0-9a-f]{64})'", workflow)
        self.assertEqual(len(images), 4)
        self.assertEqual(len(set(images)), 2)
        # Markitai Web's own runs build the Linux archive in the release's image.
        desktop = (ROOT / ".github/workflows/desktop-web.yml").read_text(encoding="utf-8")
        named = re.findall(r'"linux-amd64": "(quay\.io/pypa/manylinux_2_28_\w+@sha256:[0-9a-f]{64})"', desktop)
        self.assertEqual(named, [image for image in sorted(set(images)) if "manylinux_2_28_x86_64@" in image])

    def test_release_builds_and_publishes_markitai_desktop_around_its_own_archives(self):
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        job = workflow.split("\n  desktop:\n", 1)[1].split("\n  github-release:", 1)[0]
        for line in ["    needs: [prepare, cli]\n",
                     "    uses: ./.github/workflows/desktop-web.yml\n", "      archive: artifact\n"]:
            self.assertIn(line, job)
        # Runs on both dry runs and publish runs.
        self.assertNotIn("publish != 'true'", job)
        self.assertEqual(job.split("permissions:\n", 1)[1].split("\n    uses:", 1)[0].split(), ["contents:", "read"])
        platforms = json.loads(re.search(r"\n      platforms: '(\[[^']*\])'\n", job).group(1))
        self.assertEqual(sorted(platforms), sorted(platform.replace("/", "-") for platform in SHIPPED))

        # The called workflow takes both inputs, and has a runner and a target for each system; the
        # target's archive is the artifact the cli job keeps under that name.
        desktop = (ROOT / ".github/workflows/desktop-web.yml").read_text(encoding="utf-8")
        called = desktop.split("\n  workflow_call:\n", 1)[1].split("\npermissions:", 1)[0]
        for name in ["platforms", "archive"]:
            self.assertIn(f"\n      {name}:\n", "\n" + called)
        runners, targets = (json.loads(table) for table in
                            re.findall(r"fromJSON\('(\{[^']*\})'\)\[matrix\.platform\]", desktop)[:2])
        self.assertEqual((sorted(runners), sorted(targets)), (sorted(platforms), sorted(platforms)))
        self.assertEqual(targets, {platform.replace("/", "-"): target for platform, target in PLATFORMS.items()
                                   if platform in SHIPPED})
        self.assertLessEqual(set(targets.values()), set(TARGETS))
        taken = desktop.split("\n      - name: Take the calling run's archive\n", 1)[1].split("\n      - name:", 1)[0]
        self.assertIn("        if: inputs.archive == 'artifact'\n", taken)
        self.assertIn("          name: cli-${{ env.TARGET }}\n", taken)
        self.assertIn("          path: dist", taken)
        cli = workflow.split("\n  cli:\n", 1)[1].split("\n  # ", 1)[0]
        self.assertIn("          name: cli-${{ matrix.target }}\n", cli)
        # With that archive, nothing is restored, built or cached for it, and no e2e build is made.
        for step in ["Restore the archive", "Build the archive (manylinux_2_28)", "Install Rust", "Build the archive",
                     "Install and exercise the archive", "Keep the archive", "Build the e2e app"]:
            condition = desktop.split(f"\n      - name: {step}\n", 1)[1].split("\n        if: ", 1)[1].split("\n", 1)[0]
            self.assertIn("inputs.archive != 'artifact'", condition, step)
        pkg_upload = desktop.split("\n      - name: Keep the package\n", 1)[1]
        self.assertIn("name: markitai-desktop-${{ matrix.platform }}\n", pkg_upload)
        self.assertIn("retention-days: 14\n", pkg_upload)

        # github-release waits for desktop and stages only the desktop installer files into assets/
        # before license validation and SHA256SUMS generation (never copying helper files or SHA256SUMS).
        gh_needs = re.search(r"\n  github-release:\n    needs: \[([^\]]*)\]\n", workflow).group(1)
        self.assertIn("desktop", [part.strip() for part in gh_needs.split(",")])
        gh_job = workflow.split("\n  github-release:", 1)[1].split("\n  pypi:", 1)[0]
        self.assertIn("path: desktop-assets\n", gh_job)
        self.assertIn("pattern: 'markitai-desktop-*'\n", gh_job)
        for pat in ["markitai-*.dmg", "markitai-*.msi", "markitai_*.deb", "markitai-*-linux-*.tar.gz"]:
            self.assertIn(pat, gh_job)
        self.assertLess(gh_job.index("Stage desktop release packages"), gh_job.index("release_build.py licenses"))
        self.assertLess(gh_job.index("Stage desktop release packages"), gh_job.index("release_build.py sums"))

        # Downstream publish jobs wait on github-release / pypi, not desktop directly.
        for name in ["pypi", "mcp-registry", "website"]:
            needs = re.search(rf"\n  {name}:\n(?:    name: [^\n]*\n)?    needs: \[([^\]]*)\]\n", workflow).group(1)
            self.assertNotIn("desktop", needs, name)


class LicenseSetTests(unittest.TestCase):
    """Wheels embed and serve the CLI's workbench, so they carry the archives' license set."""

    @classmethod
    def setUpClass(cls):
        # The repository's license set, verified once: each verification reads
        # the whole evidence tree, which is slow on Windows.
        cls.licenses = release_build.release_attribution(ROOT)

    def test_wheels_carry_the_web_licenses(self):
        expected = self.licenses
        for name in ["LICENSE", "NOTICE", "vendor/web/Inter-OFL.txt", "vendor/web/KaTeX-LICENSE",
                     "vendor/web/marked-LICENSE", "vendor/web/provenance.json",
                     "licenses/libwebp/COPYING", "licenses/rav1d/COPYING", "licenses/rav1d/LICENSE-dav1d-rs"]:
            self.assertIn(name, expected)
        source = Path(release_build.__file__).read_text(encoding="utf-8")
        for function in ["build_cli", "build_wheel"]:
            body = source.split(f"def {function}(", 1)[1].split("\ndef ", 1)[0]
            self.assertIn("release_attribution(ROOT)", body)
            self.assertNotIn("package_attribution(ROOT)", body)

    def write(self, directory, version, licenses, drop=None):
        target = "aarch64-unknown-linux-gnu"
        archive = directory / archive_name(version, target)
        members = [("markitai", "file", 0o755, b"\x7fELF"), ("markitai-mcp", "link", 0o777, "markitai"),
                   ("README.md", "file", 0o644, b"# guide")]
        members += [(name, "file", 0o644, value) for name, value in licenses.items()]
        tar_with(archive, members)
        python = python_version(version)
        wheel = directory / f"markitai-{python}-cp310-abi3-{TARGETS[target]}.whl"
        with zipfile.ZipFile(wheel, "w") as bundle:
            bundle.writestr("markitai/__init__.py", b"")
            bundle.writestr(f"markitai-{python}.dist-info/METADATA", b"Name: markitai\n")
            for name, value in licenses.items():
                if name != drop:
                    bundle.writestr(f"markitai-{python}.dist-info/licenses/{name}", value)
        return archive, wheel

    def test_archive_and_wheel_sets_are_compared(self):
        licenses = self.licenses
        # check_release_licenses compares with the set verified once above.
        attribution = patch.object(release_build, "release_attribution", lambda root: licenses)
        self.enterContext(attribution)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            archive, wheel = self.write(folder, "9.8.7", licenses)
            self.assertEqual(release_build.archive_attribution(archive), licenses)
            self.assertEqual(release_build.wheel_attribution(wheel), licenses)
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                release_build.check_release_licenses(folder, "9.8.7")
            self.assertIn("2 packages", printed.getvalue())
            # Companion .tar.xz archive is checked alongside .tar.gz and the wheel.
            xz = folder / archive_name("9.8.7", "aarch64-unknown-linux-gnu", "xz")
            members = [("markitai", "file", 0o755, b"\x7fELF"), ("markitai-mcp", "link", 0o777, "markitai"),
                       ("README.md", "file", 0o644, b"# guide"),
                       *((name, "file", 0o644, value) for name, value in licenses.items())]
            with tarfile.open(xz, "w:xz") as bundle:
                for name, kind, mode, value in members:
                    info = tarfile.TarInfo(name)
                    info.mode = mode
                    if kind == "link":
                        info.type = tarfile.SYMTYPE
                        info.linkname = value
                        bundle.addfile(info)
                    else:
                        info.size = len(value)
                        bundle.addfile(info, io.BytesIO(value))
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                release_build.check_release_licenses(folder, "9.8.7")
            self.assertIn("3 packages", printed.getvalue())
            # Desktop installer files alongside CLI archives and wheels are cleanly ignored by `licenses`.
            for desktop_pkg in desktop_assets("9.8.7"):
                (folder / desktop_pkg).write_bytes(b"desktop-package-bytes")
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                release_build.check_release_licenses(folder, "9.8.7")
            self.assertIn("3 packages", printed.getvalue())
        with tempfile.TemporaryDirectory() as directory:
            self.write(Path(directory), "9.8.7", licenses, drop="vendor/web/Inter-OFL.txt")
            with self.assertRaises(SystemExit) as raised:
                release_build.check_release_licenses(Path(directory), "9.8.7")
            self.assertIn("lacks vendor/web/Inter-OFL.txt", str(raised.exception))
            self.assertIn("carry different license sets", str(raised.exception))
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(SystemExit):
            release_build.check_release_licenses(Path(directory), "9.8.7")

    def test_the_release_checks_the_downloaded_assets(self):
        workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        job = workflow.split("\n  github-release:", 1)[1]
        self.assertLess(job.index("release_build.py licenses"), job.index("release_build.py sums"))


class SdistTests(unittest.TestCase):
    def test_files_embedded_from_outside_a_crate_are_in_the_sdist(self):
        """maturin copies each crate's own files; anything else a build embeds is in SDIST_EXTRA."""
        crates = ["markitai-core", "markitai-cli", "markitai-python"]
        if (ROOT / "crates/markitai-vision").is_dir():
            crates.append("markitai-vision")
        outside = set()
        for crate in crates:
            base = ROOT / "crates" / crate
            for source in (base / "src").rglob("*.rs"):
                text = source.read_text(encoding="utf-8")
                if "test" in source.relative_to(base).as_posix():
                    continue
                for relative in re.findall(r'include_(?:bytes|str)!\(\s*"([^"]+)"', text):
                    outside.add((source.parent / relative).resolve())
                for relative in re.findall(r'env!\("CARGO_MANIFEST_DIR"\),\s*"(/[^"]+)"', text):
                    outside.add((base / relative.lstrip("/")).resolve())
        # tests/support is only included under #[cfg(test)], which a wheel build never compiles.
        outside = {path for path in outside if not path.is_relative_to(ROOT / "tests") and not any(
            path.is_relative_to(ROOT / "crates" / crate) for crate in crates)}
        self.assertTrue(outside, "the scan finds the workbench's vendored assets")
        for path in outside:
            relative = path.relative_to(ROOT).as_posix()
            self.assertTrue(any(relative == extra or relative.startswith(extra.rstrip("/") + "/")
                                for extra in release_build.SDIST_EXTRA), relative)

    def test_smoke_sdist_disables_lto_for_throwaway_wheel_only(self):
        seen_envs = []
        smoked = []

        def fake_run(command, **kwargs):
            seen_envs.append(dict(kwargs["env"]))
            wheel_dir = Path(command[command.index("--wheel-dir") + 1])
            wheel_dir.mkdir(parents=True, exist_ok=True)
            (wheel_dir / "markitai-2.0.0-cp310-abi3-linux_x86_64.whl").write_bytes(b"whl")

        with (patch.dict(os.environ, {"HOME": str(ROOT), "USERPROFILE": str(ROOT),
                                      "SOURCE_DATE_EPOCH": "1700000000"}, clear=True),
              patch.object(release_build, "run", side_effect=fake_run),
              patch.object(release_build, "smoke_wheel", side_effect=lambda *a, **kw: smoked.append((a, kw)))):
            release_build.smoke_sdist(Path("markitai-2.0.0.tar.gz"), sys.executable)
        self.assertEqual(len(seen_envs), 1)
        self.assertEqual(seen_envs[0]["CARGO_PROFILE_RELEASE_LTO"], "off")
        self.assertEqual(seen_envs[0]["CARGO_PROFILE_RELEASE_CODEGEN_UNITS"], "16")
        self.assertEqual(len(smoked), 1)
        # Published build paths keep Cargo.toml's release profile untouched.
        for fn in (release_build.build_cli, release_build.build_wheel, release_build.build_sdist):
            src = inspect.getsource(fn)
            self.assertNotIn("CARGO_PROFILE_RELEASE_LTO", src, fn.__name__)
            self.assertNotIn("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", src, fn.__name__)


class ArchiveTests(unittest.TestCase):
    def extract(self, members, name="markitai-cli-v2.0.0-x86_64-unknown-linux-gnu.tar.gz"):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        archive = Path(directory.name) / name
        tar_with(archive, members)
        return extract_release_archive(archive, Path(directory.name) / "out")

    def test_release_tar_shape(self):
        self.assertEqual(self.extract(GOOD)["members"], len(GOOD))

    def test_rejects_other_links_executables_and_paths(self):
        for members in [
            GOOD + [("evil", "link", 0o777, "/etc/passwd")],
            GOOD + [("mkai", "link", 0o777, "markitai")],
            [*GOOD[:1], ("markitai-mcp", "link", 0o777, "../markitai"), *GOOD[2:]],
            GOOD + [("tool", "file", 0o755, b"x")],
            GOOD + [("../escape", "file", 0o644, b"x")],
            GOOD + [("/abs", "file", 0o644, b"x")],
            GOOD[1:],
            [("markitai", "file", 0o700, b"x"), *GOOD[1:]],
        ]:
            with self.subTest(members=[member[0] for member in members]), self.assertRaises(SystemExit):
                self.extract(members)

    def test_windows_zip_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "markitai-cli-v2.0.0-x86_64-pc-windows-msvc.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                for name in ["markitai.exe", "markitai-mcp.exe", "LICENSE", "NOTICE"]:
                    bundle.writestr(name, b"x")
            self.assertEqual(extract_release_archive(archive, Path(directory) / "out")["members"], 4)
            bad = Path(directory) / "bad.zip"
            with zipfile.ZipFile(bad, "w") as bundle:
                for name in ["markitai.exe", "markitai-mcp.exe", "LICENSE", "NOTICE", "../x"]:
                    bundle.writestr(name, b"x")
            with self.assertRaises(SystemExit):
                extract_release_archive(bad, Path(directory) / "bad")

    def test_archive_name_and_extract_support_xz_compression(self):
        self.assertEqual(archive_name("2.0.0", "x86_64-unknown-linux-gnu", "xz"),
                         "markitai-cli-v2.0.0-x86_64-unknown-linux-gnu.tar.xz")
        self.assertEqual(archive_name("2.0.0", "aarch64-apple-darwin", "zst"),
                         "markitai-cli-v2.0.0-aarch64-apple-darwin.tar.zst")
        self.assertEqual(archive_name("2.0.0", "x86_64-pc-windows-msvc", "xz"),
                         "markitai-cli-v2.0.0-x86_64-pc-windows-msvc.zip")
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "markitai-cli-v2.0.0-x86_64-unknown-linux-gnu.tar.xz"
            with tarfile.open(archive, "w:xz") as bundle:
                for name, kind, mode, content in GOOD:
                    info = tarfile.TarInfo(name)
                    info.mode = mode
                    if kind == "link":
                        info.type = tarfile.SYMTYPE
                        info.linkname = content
                        bundle.addfile(info)
                    else:
                        info.size = len(content)
                        bundle.addfile(info, io.BytesIO(content))
            self.assertEqual(extract_release_archive(archive, Path(directory) / "out")["members"], len(GOOD))


class CaptureTests(unittest.TestCase):
    def test_a_failed_probe_shows_what_it_printed(self):
        command = [sys.executable, "-c", "import sys; print('out'); sys.exit('the cause')"]
        with self.assertRaises(SystemExit) as raised:
            release_build.capture(command)
        self.assertIn("exited 1", str(raised.exception))
        self.assertIn("out", str(raised.exception))
        self.assertIn("the cause", str(raised.exception))
        self.assertEqual(release_build.capture([sys.executable, "-c", "print('ok')"]).strip(), "ok")

    def test_a_python_probe_writes_utf8_whatever_the_locale(self):
        # Windows runners give a child Python's pipes cp1252, which has no 世界.
        probe = [sys.executable, "-c", "print('世界')"]
        with self.assertRaises(SystemExit):
            release_build.capture(probe, env={**os.environ, "PYTHONIOENCODING": "cp1252"})
        self.assertEqual(release_build.capture(probe, env={**os.environ, "PYTHONIOENCODING": "utf-8"}).strip(),
                         "世界")
        source = Path(release_build.__file__).read_text(encoding="utf-8")
        self.assertIn('"PYTHONIOENCODING": "utf-8"', source.split("def smoke_wheel", 1)[1].split("\ndef ", 1)[0])


class CrossBuildTests(unittest.TestCase):
    def test_only_the_x86_64_mac_builds_on_another_host_and_only_on_arm64_macs(self):
        check_build_host("x86_64-apple-darwin", "x86_64-apple-darwin")
        check_build_host("x86_64-apple-darwin", "aarch64-apple-darwin")
        check_build_host("aarch64-unknown-linux-gnu", "aarch64-unknown-linux-gnu")
        for target, host in [("x86_64-apple-darwin", "x86_64-unknown-linux-gnu"),
                             ("aarch64-apple-darwin", "x86_64-apple-darwin"),
                             ("x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc")]:
            with self.assertRaises(SystemExit, msg=(target, host)):
                check_build_host(target, host)

    def test_every_arm64_macos_release_build_takes_its_target_s_flags(self):
        # The CLI, the wheel with its Vision reader, and a CLI packaged for another target.
        for function in (release_build.build_cli, release_build.build_wheel):
            self.assertIn("environment = apply_target_flags(build_environment(), target)\n",
                          inspect.getsource(function), function.__name__)
        self.assertIn("    apply_path_remap(environment, root)\n    apply_target_flags(environment, args.target)\n",
                      inspect.getsource(package_cli_target.main))
        self.assertIs(release_build.apply_target_flags, ci_packages.apply_target_flags)
        self.assertIn("aarch64-apple-darwin", TARGETS)

    def test_build_environment_sets_sqlite_trim_flags(self):
        with patch.dict(os.environ, {"HOME": str(ROOT), "USERPROFILE": str(ROOT),
                                     "SOURCE_DATE_EPOCH": "1700000000"}, clear=True):
            env = release_build.build_environment()
        self.assertEqual(env["LIBSQLITE3_FLAGS"].split(), list(ci_packages.SQLITE_TRIM_FLAGS))

    def test_build_cli_also_xz_writes_both_archives_from_one_build(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            target = "x86_64-unknown-linux-gnu"
            target_dir = work / "target"
            binary = target_dir / target / "release" / "markitai"
            out = work / "dist"
            calls = []

            # 128 KiB payload repeating a 40 KiB pseudo-random block (>32 KiB gzip window,
            # well inside xz's dictionary) so .tar.xz is deterministically smaller on every host.
            block = bytes((i * 131 + (i >> 5)) & 0xFF for i in range(40 * 1024))
            fake_binary = b"\x7fELF" + block * 3 + b"GLIBC_2.28\x00"

            def fake_run(command, **kwargs):
                calls.append((command, kwargs["env"]))
                binary.parent.mkdir(parents=True, exist_ok=True)
                binary.write_bytes(fake_binary)
                binary.chmod(0o755)

            licenses = {"LICENSE": b"MIT", "NOTICE": b"notice"}
            with (patch.dict(os.environ, {"CARGO_TARGET_DIR": str(target_dir), "SOURCE_DATE_EPOCH": "1700000000"}),
                  patch.object(release_build, "host_target", return_value=target),
                  patch.object(release_build, "run", side_effect=fake_run),
                  patch.object(release_build, "verify_target_executable", return_value={"arch": "x86_64"}),
                  patch.object(release_build, "release_attribution", return_value=licenses),
                  patch.object(release_build, "cli_documentation", return_value=None),
                  contextlib.redirect_stdout(io.StringIO()) as printed):
                gz = release_build.build_cli(target, out, compression="gz", also_xz=True)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1]["LIBSQLITE3_FLAGS"].split(), list(ci_packages.SQLITE_TRIM_FLAGS))
            xz = out / gz.name.replace(".tar.gz", ".tar.xz")
            self.assertTrue(gz.is_file() and xz.is_file())
            self.assertTrue(xz.read_bytes().startswith(b"\xfd7zXZ\x00"))
            self.assertLess(xz.stat().st_size, gz.stat().st_size)
            with tarfile.open(xz, "r:xz") as bundle:
                self.assertEqual(bundle.extractfile("markitai").read(), fake_binary)
                self.assertEqual(bundle.extractfile("LICENSE").read(), b"MIT")
            summary = json.loads(printed.getvalue())
            self.assertEqual(summary["extra_archives"][0]["archive"], xz.name)

    def test_a_macos_wheel_extension_names_its_target_and_minimum(self):
        def bundle(cpu, minimum):
            command = struct.pack("<IIIIII", 0x32, 24, 1, minimum, minimum, 0)
            return b"\xcf\xfa\xed\xfe" + struct.pack("<IIIIII", cpu, 3, 8, 1, len(command), 0) + bytes(4) + command

        with tempfile.TemporaryDirectory() as directory:
            def wheel(name, content):
                path = Path(directory) / name
                with zipfile.ZipFile(path, "w") as archive:
                    archive.writestr("markitai/__init__.py", "")
                    archive.writestr("markitai/_native.abi3.so", content)
                return path

            check_macos_extension(wheel("good.whl", bundle(0x01000007, 0x0B0000)), "x86_64-apple-darwin", "11.0")
            with self.assertRaises(SystemExit):
                check_macos_extension(wheel("old.whl", bundle(0x01000007, 0x0A0C00)), "x86_64-apple-darwin", "11.0")
            with self.assertRaises(RuntimeError):
                check_macos_extension(wheel("arm.whl", bundle(0x0100000C, 0x0B0000)), "x86_64-apple-darwin", "11.0")


class GlibcTests(unittest.TestCase):
    def test_newest_symbol_version(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "elf"
            path.write_bytes(b"\x7fELF...GLIBC_2.17\x00GLIBC_2.28\x00GLIBC_2.3.4\x00GLIBC_PRIVATE\x00")
            self.assertEqual(glibc_requirement(path), (2, 28))
            path.write_bytes(b"\x7fELF")
            self.assertIsNone(glibc_requirement(path))
        self.assertEqual(release_build.GLIBC_FLOOR, (2, 28))


if __name__ == "__main__":
    unittest.main()
