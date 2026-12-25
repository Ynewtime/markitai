"""ci_cache: what the check workflow's Cargo cache keeps and when vendored crates are reused."""
from pathlib import Path
from unittest import mock
import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest

import ci_cache


class CrateOfTests(unittest.TestCase):
    def test_artifact_names_map_to_their_crate(self):
        for entry, crate in [("libmarkitai_core-0123abcd.rlib", "markitai_core"),
                             ("markitai_core-0123abcd.d", "markitai_core"),
                             ("markitai-core-0123abcd", "markitai_core"),
                             ("integration-0123abcd.exe", "integration"),
                             ("markitai_core-0123abcd.markitai_core.1.rcgu.o", "markitai_core"),
                             ("markitai-webp-sys-0123abcd", "markitai_webp_sys")]:
            self.assertEqual(ci_cache.crate_of(entry), crate, entry)


class CrateNamesTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cargo"), "Cargo is not installed")
    def test_names_come_from_the_manifests_without_any_downloaded_crate(self):
        # The cache's prune step runs offline with only this host's crates downloaded; resolving the
        # dependencies there needs other platforms' crates and fails, so nothing may need a crate at all.
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"CARGO_HOME": home}):
            workspace, vendored = ci_cache.crate_names(Path(ci_cache.__file__).resolve().parents[1])
            self.assertEqual([path for path in Path(home).rglob("*") if path.suffix == ".crate"], [])
        self.assertLessEqual({"markitai", "markitai_core", "markitai_cli"}, workspace)
        self.assertLessEqual({"pdf_inspector", "lopdf", "markitai_webp_sys", "build_script_build"}, vendored)
        self.assertNotIn("pdf2md", vendored)

    def test_every_vendored_crate_is_a_workspace_of_its_own(self):
        # Cargo looks past a root that excludes a crate: without the crate's own table, this
        # checkout inside another Cargo workspace (.claude/worktrees/*) cannot read its manifest.
        root = Path(ci_cache.__file__).resolve().parents[1]
        manifests = sorted((root / "vendor").glob("*/Cargo.toml"))
        self.assertTrue(manifests)
        for manifest in manifests:
            self.assertRegex(manifest.read_text(encoding="utf-8"), r"(?m)^\[workspace\]$", manifest)
        rust_dirs = ci_cache.rust_vendor_dirs(root)
        self.assertEqual(rust_dirs, [m.parent.relative_to(root).as_posix() for m in manifests])
        self.assertNotIn("vendor/web", rust_dirs)

    def test_a_cargo_failure_shows_cargos_message(self):
        failed = subprocess.CompletedProcess([], 101, stdout="", stderr="error: failed to download `x v1.0.0`\n")
        stderr = io.StringIO()
        with mock.patch.object(ci_cache.subprocess, "run", return_value=failed), \
                contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            ci_cache.crate_names(Path("."))
        self.assertIn("failed to download `x v1.0.0`", stderr.getvalue())
        self.assertIn("exited with 101", str(raised.exception))

    def test_cargo_metadata_and_git_force_utf8_encoding(self):
        ok = subprocess.CompletedProcess([], 0, stdout='{"packages":[]}\n', stderr="")
        with mock.patch.object(ci_cache.subprocess, "run", return_value=ok) as patched:
            ci_cache.cargo_metadata(Path("."))
            ci_cache.git(Path("."), "rev-parse", "HEAD")
        for call in patched.call_args_list:
            self.assertEqual(call.kwargs.get("encoding"), "utf-8", call)


LOCK = """version = 4

[[package]]
name = "markitai-core"
version = "2.3.0"

[[package]]
name = "serde"
version = "1.0.1"
source = "registry+https://github.com/rust-lang/crates.io-index"
"""


class DependencyKeyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "crates" / "core").mkdir(parents=True)
        self.write(LOCK, '[workspace.package]\nversion = "2.3.0"\n')

    def write(self, lock, manifest):
        (self.root / "Cargo.lock").write_text(lock)
        (self.root / "Cargo.toml").write_text(manifest)
        (self.root / "crates" / "core" / "Cargo.toml").write_text('[package]\nversion.workspace = true\n')
        return ci_cache.dependency_key(self.root)

    def test_a_release_commit_keeps_the_key(self):
        key = ci_cache.dependency_key(self.root)
        self.assertEqual(self.write(LOCK.replace("2.3.0", "2.4.0"), '[workspace.package]\nversion = "2.4.0"\n'), key)

    def test_a_dependency_or_profile_change_changes_it(self):
        key = ci_cache.dependency_key(self.root)
        self.assertNotEqual(self.write(LOCK.replace("1.0.1", "1.0.2"), '[workspace.package]\nversion = "2.3.0"\n'),
                            key)
        self.assertNotEqual(self.write(LOCK, '[workspace.package]\nversion = "2.3.0"\n[profile.dev]\nopt-level = 1\n'),
                            key)


class CacheTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.target = self.root / "target"
        self.git("init", "-q")
        (self.root / "vendor" / "lib").mkdir(parents=True)
        (self.root / "vendor" / "lib" / "Cargo.toml").write_text('[package]\nname = "lib"\nversion = "0.1.0"\n')
        (self.root / "vendor" / "lib" / "lib.rs").write_text("pub fn a() {}\n")
        (self.root / "vendor" / "web").mkdir(parents=True)
        (self.root / "vendor" / "web" / "marked.js").write_text("console.log('v1');\n")
        self.commit()
        names = mock.patch.object(ci_cache, "crate_names", return_value=({"markitai_core", "integration"},
                                                                          {"pdf_inspector"}))
        names.start()
        self.addCleanup(names.stop)
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def git(self, *arguments):
        subprocess.run(["git", *arguments], cwd=self.root, check=True, capture_output=True)

    def commit(self):
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "c")

    def artifact(self, relative, mtime=None):
        path = self.target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        if mtime is not None:
            os.utime(path, (mtime, mtime))
        return path

    def build(self):
        kept = [self.artifact("debug/deps/libserde-1111.rlib"), self.artifact("debug/.fingerprint/serde-1111/a"),
                self.artifact("debug/build/markitai-webp-sys-2222/out/a.o"),
                self.artifact("debug/deps/libpdf_inspector-3333.rlib")]
        dropped = [self.artifact("debug/deps/libmarkitai_core-4444.rlib"),
                   self.artifact("debug/deps/integration-5555"), self.artifact("debug/.fingerprint/markitai-core-4444/a"),
                   self.artifact("debug/markitai"), self.artifact("debug/incremental/x"), self.artifact("nextest/x"),
                   self.artifact(".rustc_info.json")]
        return kept, dropped

    def test_prune_keeps_dependencies_and_records_the_vendor_tree(self):
        kept, dropped = self.build()
        ci_cache.prune(self.root, self.target)
        self.assertEqual([path for path in kept if not path.exists()], [])
        self.assertEqual([path for path in dropped if path.exists()], [])
        state = json.loads((self.target / ci_cache.STATE).read_text())
        self.assertEqual(state, {"vendor": ci_cache.vendor_tree(self.root)})

    def test_restore_ages_vendor_sources_only_for_the_same_tree(self):
        self.build()
        ci_cache.prune(self.root, self.target)
        source = self.root / "vendor" / "lib" / "lib.rs"
        web_asset = self.root / "vendor" / "web" / "marked.js"
        web_mtime = web_asset.stat().st_mtime
        vendor_key_before = ci_cache.vendor_tree(self.root)
        ci_cache.restore(self.root, self.target)
        self.assertEqual(source.stat().st_mtime, ci_cache.OLD)
        self.assertEqual(source.parent.stat().st_mtime, ci_cache.OLD)
        self.assertEqual((self.root / "vendor").stat().st_mtime, ci_cache.OLD)
        # Non-Rust vendor/web/ assets are untouched by restore and excluded from vendor_tree.
        self.assertEqual(web_asset.stat().st_mtime, web_mtime)

        web_asset.write_text("console.log('v2');\n")
        self.commit()
        self.assertEqual(ci_cache.vendor_tree(self.root), vendor_key_before)

        source.write_text("pub fn b() {}\n")
        self.commit()
        self.assertNotEqual(ci_cache.vendor_tree(self.root), vendor_key_before)
        ci_cache.restore(self.root, self.target)
        self.assertGreater(source.stat().st_mtime, ci_cache.OLD)
        self.assertFalse(json.loads((self.target / ci_cache.STATE).read_text())["vendor_reused"])

    def test_prune_after_a_vendor_change_drops_the_old_vendored_artifacts(self):
        self.build()
        ci_cache.prune(self.root, self.target)
        old = self.artifact("debug/deps/libpdf_inspector-3333.rlib", mtime=time.time() - 3600)
        (self.root / "vendor" / "lib" / "lib.rs").write_text("pub fn b() {}\n")
        self.commit()
        ci_cache.restore(self.root, self.target)
        new = self.artifact("debug/deps/libpdf_inspector-6666.rlib", mtime=time.time() + 60)
        other = self.artifact("debug/deps/libserde-1111.rlib", mtime=time.time() - 3600)
        ci_cache.prune(self.root, self.target)
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())
        self.assertTrue(other.exists())

    def test_restore_without_a_cache_changes_nothing(self):
        source = self.root / "vendor" / "lib" / "lib.rs"
        before = source.stat().st_mtime
        ci_cache.restore(self.root, self.target)
        self.assertEqual(source.stat().st_mtime, before)
        self.assertFalse((self.target / ci_cache.STATE).exists())


class CliBinaryKeyTests(unittest.TestCase):
    def test_cli_binary_source_filter_includes_cli_inputs_and_excludes_tests_and_docs(self):
        vendors = ["vendor/lopdf", "vendor/pdf-inspector"]
        inside = [
            "Cargo.toml",
            "Cargo.lock",
            ".cargo/config.toml",
            "crates/markitai-core/src/lib.rs",
            "crates/markitai-core/build.rs",
            "crates/markitai-core/tests/fixtures/config_defaults.json",
            "crates/markitai-cli/src/main.rs",
            "crates/markitai-cli/src/server/web/dist/app.js.gz",
            "crates/markitai-vision/src/lib.rs",
            "crates/markitai-vision/Cargo.toml",
            "vendor/lopdf/src/lib.rs",
            "vendor/web/marked.js",
            "licenses/pricing/source-rows.json",
            "docs/schema/document-v1.schema.json",
        ]
        outside = [
            "crates/markitai-core/tests/pdf_structural_gate.rs",
            "crates/markitai-cli/tests/workflows.rs",
            "crates/markitai-vision/tests/vision.rs",
            "crates/markitai-cli/src/server/web/src/lib/workbench.test.ts",
            "crates/markitai-cli/src/server/web/src/app.tsx",
            "crates/markitai-ffi/src/lib.rs",
            "docs/cli.md",
            "README.md",
            "scripts/check.py",
        ]
        for path in inside:
            self.assertTrue(ci_cache.is_cli_binary_source(path, vendors), path)
        for path in outside:
            self.assertFalse(ci_cache.is_cli_binary_source(path, vendors), path)

    def test_cli_binary_key_is_deterministic_hex(self):
        root = Path(ci_cache.__file__).resolve().parents[1]
        self.assertRegex(ci_cache.cli_binary_key(root), "^[0-9a-f]{32}$")


class PruneRemoteTests(unittest.TestCase):
    def test_select_stale_caches_groups_lanes_and_keeps_newest_two_on_main_only(self):
        caches = [
            # ubuntu-24.04 lane (3 entries across toolchain bump -> oldest pruned)
            {"id": 10, "ref": "refs/heads/main", "created_at": "2026-12-20T00:00:00Z",
             "key": "check-v1-ubuntu-24.04-rust1.98.0-aaa-bbb"},
            {"id": 11, "ref": "refs/heads/main", "created_at": "2026-12-21T00:00:00Z",
             "key": "check-v1-ubuntu-24.04-rust1.99.1-aaa-ccc"},
            {"id": 12, "ref": "refs/heads/main", "created_at": "2026-12-22T00:00:00Z",
             "key": "check-v1-ubuntu-24.04-rust1.99.1-ddd-ccc"},
            # ubuntu-24.04-arm is a distinct lane (must not collide with ubuntu-24.04)
            {"id": 20, "ref": "refs/heads/main", "created_at": "2026-12-20T00:00:00Z",
             "key": "check-v1-ubuntu-24.04-arm-rust1.99.1-aaa-bbb"},
            {"id": 21, "ref": "refs/heads/main", "created_at": "2026-12-21T00:00:00Z",
             "key": "check-v1-ubuntu-24.04-arm-rust1.99.1-ccc-ddd"},
            # macos-15 vs macos-15-cross-x86_64-apple-darwin are distinct lanes
            {"id": 30, "ref": "refs/heads/main", "created_at": "2026-12-20T00:00:00Z",
             "key": "check-v1-macos-15-rust1.99.1-aaa-bbb"},
            {"id": 31, "ref": "refs/heads/main", "created_at": "2026-12-21T00:00:00Z",
             "key": "check-v1-macos-15-cross-x86_64-apple-darwin-rust1.99.1-aaa-bbb"},
            # desktop-web-cargo-v1 and website-cli-v1 lanes are also pruned
            {"id": 40, "ref": "refs/heads/main", "created_at": "2026-12-19T00:00:00Z",
             "key": "website-cli-v1-ubuntu-24.04-rust1.99.1-111"},
            {"id": 41, "ref": "refs/heads/main", "created_at": "2026-12-20T00:00:00Z",
             "key": "website-cli-v1-ubuntu-24.04-rust1.99.1-222"},
            {"id": 42, "ref": "refs/heads/main", "created_at": "2026-12-21T00:00:00Z",
             "key": "website-cli-v1-ubuntu-24.04-rust1.99.1-333"},
            # Other ref and unmanaged keys are never touched
            {"id": 50, "ref": "refs/pull/42/merge", "created_at": "2026-12-01T00:00:00Z",
             "key": "check-v1-ubuntu-24.04-rust1.99.1-pr-cache"},
            {"id": 60, "ref": "refs/heads/main", "created_at": "2026-12-01T00:00:00Z",
             "key": "bun-linux-x64-1.5.0"},
        ]
        stale = ci_cache.select_stale_caches(caches, ref="refs/heads/main", keep=2)
        self.assertEqual([item["id"] for item in stale], [10, 40])

    def test_prune_remote_deletes_only_stale_caches_and_ignores_404(self):
        pages = [{"actions_caches": [
            {"id": 1, "ref": "refs/heads/main", "created_at": "2026-12-20T00:00:00Z",
             "key": "check-v1-ubuntu-24.04-rust1.99.1-old1-v1"},
            {"id": 2, "ref": "refs/heads/main", "created_at": "2026-12-21T00:00:00Z",
             "key": "check-v1-ubuntu-24.04-rust1.99.1-old2-v1"},
            {"id": 3, "ref": "refs/heads/main", "created_at": "2026-12-22T00:00:00Z",
             "key": "check-v1-ubuntu-24.04-rust1.99.1-new-v1"},
        ]}]
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            if "-X" not in command:
                return subprocess.CompletedProcess(command, 0, stdout=json.dumps(pages), stderr="")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        with mock.patch.object(ci_cache.subprocess, "run", side_effect=fake_run), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = ci_cache.prune_remote("owner/repo", ref="refs/heads/main", keep=2)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1], ["gh", "api", "-X", "DELETE", "repos/owner/repo/actions/caches/1"])
        self.assertIn("pruned 1 of 1", out.getvalue())


if __name__ == "__main__":
    unittest.main()
