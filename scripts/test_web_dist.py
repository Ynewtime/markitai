"""The committed web workbench build (crates/markitai-cli/src/server/web/dist).

`cargo build` embeds dist/ without Bun, so these checks keep it honest: every
file matches manifest.json, the manifest's source digest matches the sources
(stale output fails without Bun), compressed twins decode to their originals,
the vendored files match vendor/web/provenance.json, and with Bun and the
pinned toolchain installed the bundle is rebuilt and compared byte for byte,
and the workbench tests, the CSS scale check and the colour-contrast check run.
"""

import gzip
import hashlib
import json
import os
import pathlib
import re
import shutil
import contextlib
import io
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import bounded_run
import check
from web_deps import locked_package, stale_web_dependencies

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEB = ROOT / "crates/markitai-cli/src/server/web"
DIST = WEB / "dist"
VENDOR = ROOT / "vendor/web"
WEB_RS = ROOT / "crates/markitai-cli/src/server/web.rs"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def source_files():
    """The files build.mjs hashes, in its order."""
    files = []

    def walk(directory):
        for path in sorted(directory.iterdir(), key=lambda item: item.name):
            if path.is_dir():
                walk(path)
            elif not path.name.endswith(".test.ts"):
                files.append(path)

    walk(WEB / "src")
    walk(WEB / "public")
    files.extend(WEB / name for name in ["build.mjs", "bun.lock", "tsconfig.json"])
    return files


def source_digest():
    digest = hashlib.sha256()
    for path in source_files():
        digest.update(path.relative_to(WEB).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


class WebDistTest(unittest.TestCase):
    def setUp(self):
        bounded_run.watch(self)
        self.manifest = json.loads((DIST / "manifest.json").read_text(encoding="utf-8"))

    def test_every_built_file_matches_the_manifest(self):
        listed = set(self.manifest["files"])
        present = {path.name for path in DIST.iterdir() if path.name != "manifest.json"}
        self.assertEqual(present, listed)
        for name, record in self.manifest["files"].items():
            data = (DIST / name).read_bytes()
            self.assertEqual(len(data), record["bytes"], name)
            self.assertEqual(sha256(data), record["sha256"], name)

    def test_the_build_is_not_older_than_its_sources(self):
        self.assertEqual(
            self.manifest["source_digest"],
            source_digest(),
            "dist/ is stale: run `bun install --frozen-lockfile && bun build.mjs` in crates/markitai-cli/src/server/web",
        )

    def test_compressed_assets_decode_cleanly_and_match_vendored_originals(self):
        for name in sorted(self.manifest["files"]):
            if not name.endswith(".gz"):
                continue
            compressed = (DIST / name).read_bytes()
            plain = gzip.decompress(compressed)
            self.assertGreater(len(plain), len(compressed), name)
            plain.decode("utf-8")
        for name in ["marked.js", "purify.js"]:
            original = (VENDOR / name).read_bytes()
            self.assertEqual(gzip.decompress((DIST / f"{name}.gz").read_bytes()), original, name)
            self.assertEqual(self.manifest["vendor"][name], sha256(original), name)

    def test_the_server_embeds_only_listed_files(self):
        source = WEB_RS.read_text(encoding="utf-8")
        embedded = set(re.findall(r'dist!\("([^"]+)"\)', source))
        self.assertTrue(embedded, "web.rs embeds nothing from dist/")
        self.assertTrue(embedded <= set(self.manifest["files"]), embedded - set(self.manifest["files"]))
        for name in re.findall(r'vendor!\("([^"]+)"\)', source):
            self.assertTrue((VENDOR / name).is_file(), name)
        # The page loads exactly these, all same-origin.
        html = (DIST / "index.html").read_text(encoding="utf-8")
        for reference in re.findall(r'(?:src|href)="([^"]+)"', html):
            self.assertTrue(reference.startswith("/ui/"), reference)
        self.assertNotIn("style=", html)

    def test_vendored_files_match_their_provenance(self):
        entries = json.loads((VENDOR / "provenance.json").read_text(encoding="utf-8"))
        by_file = {entry["file"]: entry for entry in entries}
        for path in VENDOR.iterdir():
            if path.name == "provenance.json":
                continue
            self.assertIn(path.name, by_file, f"{path.name} has no provenance entry")
            data = path.read_bytes()
            self.assertEqual(by_file[path.name]["bytes"], len(data), path.name)
            self.assertEqual(by_file[path.name]["sha256"], sha256(data), path.name)
        for entry in entries:
            target = (VENDOR / entry["file"]).resolve()
            self.assertTrue(target.is_file(), entry["file"])
            self.assertEqual(entry["sha256"], sha256(target.read_bytes()), entry["file"])
            # A package that ships no licence text names its repository's file at a pinned commit.
            pinned = re.fullmatch(r"https://raw\.githubusercontent\.com/[\w.-]+/[\w.-]+/[0-9a-f]{40}/[\w./-]+", entry["source"])
            self.assertTrue(entry["source"].startswith("https://registry.npmjs.org/") or pinned, entry["file"])

    def test_pele_licence_evidence_follows_the_locked_version(self):
        # package.json takes any pele 1.x from 1.13.0, so `bun update pele` can move the lock: the licence copy,
        # its provenance entry and the NOTICE line must then be refreshed to the version the build bundles.
        locked = locked_package("pele", WEB)
        entry = next(entry for entry in json.loads((VENDOR / "provenance.json").read_text(encoding="utf-8")) if entry["file"] == "pele-LICENSE")
        stale = "refresh vendor/web/pele-LICENSE, its provenance entry and NOTICE for the locked pele (see docs/web-ui.md)"
        self.assertEqual(entry["version"], locked["version"], stale)
        self.assertEqual(entry["package_integrity"], locked["integrity"], stale)
        self.assertEqual(entry["source"], locked["resolved"], stale)
        self.assertIn(f"Pele {locked['version']} (MIT", (ROOT / "NOTICE").read_text(encoding="utf-8"), stale)
        installed = WEB / "node_modules/pele"
        if (installed / "LICENSE").is_file() and json.loads((installed / "package.json").read_text(encoding="utf-8"))["version"] == locked["version"]:
            self.assertEqual((VENDOR / "pele-LICENSE").read_bytes(), (installed / "LICENSE").read_bytes(), stale)

    def _require_bun(self, *, need_preact=False):
        missing = []
        if not shutil.which("bun"):
            missing.append("Bun is not installed")
        if need_preact and not (WEB / "node_modules/preact").is_dir():
            missing.append("the pinned web toolchain (node_modules/preact) is not installed")
        if missing:
            reason = "; ".join(missing)
            if os.environ.get("CI"):
                self.fail(f"CI requires Bun for web workbench checks: {reason}")
            self.skipTest(reason)

    def test_a_rebuild_reproduces_dist(self):
        self._require_bun(need_preact=True)
        result = bounded_run.run(["bun", "build.mjs", "--check"], cwd=WEB, encoding="utf-8", errors="replace", timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_the_workbench_unit_tests_css_scale_and_contrast_pass(self):
        self._require_bun()
        tests = sorted(str(path.relative_to(WEB)) for path in (WEB / "src").rglob("*.test.ts"))
        self.assertTrue(tests)
        # The tests import the locked packages; without them two files fail only by "test failed".
        stale = stale_web_dependencies(WEB)
        if stale:
            self.fail(f"run `bun install --frozen-lockfile` in {WEB.relative_to(ROOT).as_posix()} (scripts/check.py does when needed): "
                      + "; ".join(stale[:3]) + (f"; {len(stale) - 3} more" if len(stale) > 3 else ""))
        for command in [
            ["bun", "test", *tests],
            ["bun", "run", "typecheck"],
            ["bun", "scripts/check-css-scale.mjs"],
            ["bun", "scripts/check-contrast.mjs"],
            ["bun", "scripts/check-copy.mjs"],
            ["bun", "scripts/check-test-style.mjs"],
        ]:
            result = bounded_run.run(command, cwd=WEB, encoding="utf-8", errors="replace", timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-4000:])

    def test_missing_bun_fails_in_ci_and_skips_locally(self):
        with patch("shutil.which", return_value=None):
            with patch.dict(os.environ, {"CI": "true"}):
                with self.assertRaises(AssertionError):
                    self._require_bun()
                with self.assertRaises(AssertionError):
                    self._require_bun(need_preact=True)
            cleaned = {key: value for key, value in os.environ.items() if key != "CI"}
            with patch.dict(os.environ, cleaned, clear=True):
                with self.assertRaises(unittest.SkipTest):
                    self._require_bun()
                with self.assertRaises(unittest.SkipTest):
                    self._require_bun(need_preact=True)


class WebDependencyTest(unittest.TestCase):
    """node_modules against bun.lock, and check.py's `bun install --frozen-lockfile` when they differ."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.web = pathlib.Path(temporary.name)
        (self.web / "bun.lock").write_text(
            '{\n'
            '  "lockfileVersion": 2,\n'
            '  "workspaces": { "": { "devDependencies": { "preact": "11.3.0", }, }, },\n'
            '  "packages": {\n'
            '    "preact": ["preact@11.3.0", "", {}, "sha512-aaa=="],\n'
            '    "@typescript/typescript-aix-ppc64": ["@typescript/typescript-aix-ppc64@7.1.2", "", { "os": "aix", "cpu": "ppc64" }, "sha512-bbb=="],\n'
            '    "a/b": ["b@2.0.0", "", {}, "sha512-ccc=="],\n'
            '    "local": ["local@workspace:../local", {}],\n'
            '  },\n'
            '}\n',
            encoding="utf-8",
        )

    def install(self, key, version):
        (self.web / key).mkdir(parents=True, exist_ok=True)
        (self.web / key / "package.json").write_text(json.dumps({"version": version}), encoding="utf-8")

    def test_missing_or_other_versions_are_named_and_other_platforms_may_be_absent(self):
        self.assertEqual(stale_web_dependencies(self.web), ["preact is not installed", "b is not installed"])
        self.install("node_modules/preact", "10.29.8")
        self.install("node_modules/a/node_modules/b", "2.0.0")
        self.assertEqual(stale_web_dependencies(self.web), ["preact 10.29.8 is installed, the lockfile has 11.3.0"])
        self.install("node_modules/preact", "11.3.0")
        self.install("node_modules/@typescript/typescript-aix-ppc64", "7.0.2")
        self.assertEqual(stale_web_dependencies(self.web), ["@typescript/typescript-aix-ppc64 7.0.2 is installed, the lockfile has 7.1.2"])
        self.install("node_modules/@typescript/typescript-aix-ppc64", "7.1.2")
        self.assertEqual(stale_web_dependencies(self.web), [])

    def test_missing_current_platform_native_package_is_reported_stale(self):
        import web_deps
        current_os, current_cpu = web_deps._current_platform()
        native_name = f"@typescript/typescript-{current_os}-{current_cpu}"
        (self.web / "bun.lock").write_text(
            json.dumps(
                {
                    "lockfileVersion": 2,
                    "workspaces": {"": {"devDependencies": {"typescript": "7.1.2"}}},
                    "packages": {
                        "typescript": [
                            "typescript@7.1.2",
                            "",
                            {"optionalDependencies": {native_name: "7.1.2", "@typescript/typescript-aix-ppc64": "7.1.2"}},
                            "sha512-ts==",
                        ],
                        native_name: [
                            f"{native_name}@7.1.2",
                            "",
                            {"os": current_os, "cpu": current_cpu},
                            "sha512-nat==",
                        ],
                        "@typescript/typescript-aix-ppc64": [
                            "@typescript/typescript-aix-ppc64@7.1.2",
                            "",
                            {"os": "aix", "cpu": "ppc64"},
                            "sha512-aix==",
                        ],
                    },
                }
            ),
            encoding="utf-8",
        )
        self.install("node_modules/typescript", "7.1.2")
        self.assertEqual(stale_web_dependencies(self.web), [f"{native_name} is not installed"])
        self.install(f"node_modules/{native_name}", "7.1.2")
        self.assertEqual(stale_web_dependencies(self.web), [])

    def run_check(self, tools, stale):
        runs, out, err = [], io.StringIO(), io.StringIO()
        with (patch("check.WEB", self.web), patch("check.stale_web_dependencies", return_value=stale),
              patch("check.shutil.which", side_effect=lambda name, path=None: tools.get(name)),
              patch("check.subprocess.run", side_effect=lambda command, **kwargs: runs.append((command, kwargs)) or
                    subprocess.CompletedProcess(command, 0)),
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(err)):
            code = check.install_web_dependencies(self.web.parent, {"PATH": "synthetic"})
        return code, runs, out.getvalue() + err.getvalue()

    def test_check_runs_bun_install_only_when_the_packages_differ(self):
        tools = {"bun": "/opt/bun/bin/bun"}
        self.assertEqual(self.run_check(tools, []), (0, [], ""))
        code, runs, said = self.run_check(tools, ["pele is not installed", "preact is not installed"])
        self.assertEqual(code, 0)
        self.assertEqual([(command, kwargs["cwd"]) for command, kwargs in runs],
                         [(["/opt/bun/bin/bun", "install", "--frozen-lockfile"], self.web)])
        self.assertIn("differs from bun.lock (pele is not installed and 1 more); running bun install --frozen-lockfile", said)
        # Without Bun the web tests skip.
        self.assertEqual(self.run_check({}, ["pele is not installed"]), (0, [], ""))


if __name__ == "__main__":
    unittest.main()
