"""Offline license-provenance counterexamples; never compile or download."""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import unittest
import tarfile
import zipfile

from license_overlay import DISK, MAX_FILE, MAX_FILES, _relative, stage_overlay, upstream_files
from ci_packages import supplement_wheel_licenses, verify_node_licenses
from package_go_static import bundle_licenses, inventory, package_archive, unpack_verified

VENDOR = Path(__file__).resolve().parents[1] / "licenses/upstream"
# Windows refuses symlinks to accounts without Developer Mode or administrator rights.
ERROR_PRIVILEGE_NOT_HELD = 1314


class MemoryFiles:
    """`license_overlay.Disk` over a dict of `{absolute Path: bytes}`."""

    def __init__(self, store):
        self.store = store

    def under(self, root):
        prefix = os.path.join(str(root), "")
        return [path for path in self.store if str(path).startswith(prefix)]

    def exists(self, path):
        return path in self.store or bool(self.under(path))

    def listing(self, root):
        found = self.under(root)
        if not found:
            raise RuntimeError("License evidence root must be a real directory")
        if len(found) > MAX_FILES * 4:
            raise RuntimeError("License evidence must not contain symlinks or excessive entries")
        start = len(os.path.join(str(root), ""))
        return {str(path)[start:].replace(os.sep, "/"): (path, len(self.store[path])) for path in found}

    def read(self, key):
        return self.store[key][:MAX_FILE + 1]

    def package(self, directory, name):
        path = directory / str(_relative(name))
        if path not in self.store:
            raise FileNotFoundError(path)
        if len(self.store[path]) > MAX_FILE:
            raise RuntimeError("License evidence must be a bounded regular file")
        return self.store[path]

    def write_new(self, path, raw):
        if path in self.store:
            raise FileExistsError(path)
        self.store[path] = raw


class LicenseOverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        contents = {}
        for path in VENDOR.rglob("*"):
            if path.is_file():
                contents[PurePosixPath("repository/licenses/upstream", path.relative_to(VENDOR).as_posix())] = path.read_bytes()
        cls.contents = contents
        cls.manifest_data = json.loads((VENDOR / "manifest.json").read_text(encoding="utf-8"))
        # Extract the real published .cargo_vcs_info.json and Cargo.toml.orig from
        # selectors-0.41.0.crate so live-package matching tests use real bytes.
        with tarfile.open(VENDOR / "source-archives/selectors-0.41.0.crate") as archive:
            cls.selectors_vcs = archive.extractfile("selectors-0.41.0/.cargo_vcs_info.json").read()
            cls.selectors_orig = archive.extractfile("selectors-0.41.0/Cargo.toml.orig").read()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.files = MemoryFiles({self.root / name: raw for name, raw in self.contents.items()})
        self.repository = self.root / "repository"
        self.vendor = self.repository / "licenses/upstream"
        self.manifest = json.loads(self.read_text(self.vendor / "manifest.json"))
        self.destination = self.root / "module/licenses/upstream"
        # Populate a synthetic registry tree with real bytes for selectors-0.41.0.
        sel_dir = self.root / "registry/selectors-0.41.0"
        self.write(sel_dir / ".cargo_vcs_info.json", self.selectors_vcs)
        self.write(sel_dir / "Cargo.toml.orig", self.selectors_orig)
        sel = next(p for p in self.manifest["packages"] if p["name"] == "selectors")
        self.selectors_pkg = {
            "id": sel["id"], "name": sel["name"], "version": sel["version"],
            "source": "registry+fixture", "license": sel["declared_license"],
            "license_file": None, "repository": sel["repository"],
            "manifest_path": str(sel_dir / "Cargo.toml"),
        }

    def stage(self, packages):
        return stage_overlay(self.vendor, self.destination, packages, files=self.files)

    def write(self, path, content):
        self.files.store[Path(path)] = content.encode("utf-8") if isinstance(content, str) else content

    def read(self, path):
        path = Path(path)
        return self.files.store[path] if path in self.files.store else path.read_bytes()

    def read_text(self, path):
        return self.read(path).decode("utf-8")

    def remove(self, path):
        del self.files.store[Path(path)]

    def exists(self, path):
        return self.files.exists(Path(path)) or Path(path).exists()

    def remove_tree(self, root):
        for path in self.files.under(Path(root)):
            del self.files.store[path]

    def materialize(self):
        for path, raw in self.files.store.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)

    def seal(self, name):
        """Rehash one changed test input to exercise semantic checks separately."""
        raw = self.read(self.vendor / name)
        path = self.vendor / "inventory.json"
        value = json.loads(self.read_text(path))
        row = next(entry for entry in value["files"] if entry["path"] == name)
        row.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        self.write(path, json.dumps(value))

    def save_manifest(self):
        self.write(self.vendor / "manifest.json", json.dumps(self.manifest))
        self.seal("manifest.json")

    def test_complete_overlay_validates_and_bundles_with_static_go_packaging(self):
        ffi = self.repository / "crates/ffi"
        ffi.mkdir(parents=True)
        for name in ["LICENSE", "NOTICE"]:
            self.write(self.repository / name, "Fixture root notice\n")
        root_package = {"id": "fixture-ffi", "name": "markitai-ffi", "version": "1",
                        "source": None, "license": "MIT", "manifest_path": str(ffi / "Cargo.toml")}
        metadata = {"packages": [root_package, self.selectors_pkg],
                    "resolve": {"nodes": [{"id": "fixture-ffi", "deps": [{"pkg": self.selectors_pkg["id"]}]},
                                          {"id": self.selectors_pkg["id"], "deps": []}]}}
        sysroot = self.root / "rust"
        toolchain = sysroot / "share/doc/rust/LICENSE-test"
        toolchain.parent.mkdir(parents=True)
        self.write(toolchain, "Fixture toolchain notice\n")
        self.destination.parent.parent.mkdir(parents=True)
        self.materialize()
        record = bundle_licenses(metadata, self.destination.parent, self.repository, sysroot)
        self.assertEqual(record["legal_review"], "not_performed")
        self.assertEqual(record["upstream_overlay"]["matched_packages"], 1)
        self.assertEqual(record["upstream_overlay"]["complete_text_packages"], 1)
        self.assertEqual(record["upstream_overlay"]["notice_only_packages"], 0)
        self.assertEqual(record["unresolved"], [])
        self.assertEqual(inventory(self.vendor), inventory(self.destination))
        archive = self.root / "licenses.tgz"
        expected = package_archive(self.destination.parent.parent, archive)
        unpack_verified(archive, self.root / "installed", expected)
        self.assertEqual(inventory(self.root / "installed/licenses/upstream"), inventory(self.vendor))

    def test_resealed_stale_unresolved_or_count_summary_fails_before_copying(self):
        original = json.loads(json.dumps(self.manifest))
        variants = [("unresolved", None), ("historical_text_packages", 0),
                    ("full_license_text_packages", 17), ("notice_only_packages", 1),
                    ("requested_packages", 17), ("exact_commit_manifest_matches", 17),
                    ("overlay_files", 32), ("source_archives", True)]
        for field, value in variants:
            with self.subTest(field=field):
                self.manifest = json.loads(json.dumps(original))
                if field == "unresolved":
                    self.manifest["unresolved_full_license_text"] = ["registry+fixture#x@1.0"]
                else:
                    self.manifest["summary"][field] = value
                self.save_manifest()
                with self.assertRaisesRegex(RuntimeError, "summary differs"):
                    self.stage([self.selectors_pkg])
                self.assertFalse(self.exists(self.destination))

    def test_a_new_version_cannot_inherit_old_version_license_evidence(self):
        future = dict(self.selectors_pkg, id="registry+fixture#selectors@99.0", version="99.0")
        result = self.stage([future])
        self.assertEqual(result["packages"], {})
        self.assertEqual(result["record"]["matched_packages"], 0)

    def test_current_package_vcs_original_and_license_must_match(self):
        for kind in ["vcs", "original", "license"]:
            with self.subTest(kind=kind):
                package = dict(self.selectors_pkg)
                directory = Path(package["manifest_path"]).parent
                name = ".cargo_vcs_info.json" if kind == "vcs" else "Cargo.toml.orig"
                previous = self.read(directory / name)
                if kind == "license":
                    package["license"] = "MIT"
                else:
                    self.write(directory / name, previous + b"\n")
                with self.assertRaisesRegex(RuntimeError, "differs"):
                    self.stage([package])
                self.assertFalse(self.exists(self.destination))
                self.write(directory / name, previous)

    def test_changed_asset_bytes_fail_before_copying(self):
        asset = self.manifest["packages"][0]["assets"][0]["path"]
        self.write(self.vendor / asset, b"substituted text")
        with self.assertRaisesRegex(RuntimeError, "identity differs"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))
        self.seal(asset)
        with self.assertRaisesRegex(RuntimeError, "identity differs"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

    def test_notice_classification_and_upstream_url_are_checked(self):
        notice = next(p for p in self.manifest["packages"] if p["name"] == "objc2")
        notice["complete_license_options_present"] = []
        self.save_manifest()
        with self.assertRaisesRegex(RuntimeError, "cannot claim"):
            self.stage([])
        notice["complete_license_options_present"] = ["MIT"]
        notice["assets"][0]["source_url"] = "https://raw.githubusercontent.com/example/other/main/LICENSE"
        self.save_manifest()
        with self.assertRaisesRegex(RuntimeError, "outside the attributed commit"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

    def test_notice_extraction_must_equal_exact_source_byte_range(self):
        selector = next(p for p in self.manifest["packages"] if p["name"] == "selectors")
        selector["assets"][0]["source_byte_range"]["end_exclusive"] -= 1
        self.save_manifest()
        with self.assertRaisesRegex(RuntimeError, "source bytes"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

    def test_inventory_rejects_symlinks(self):
        self.materialize()
        source = self.vendor / "README.md"
        outside = self.root / "readme"
        source.rename(outside)
        try:
            source.symlink_to(outside)
        except OSError as error:
            if getattr(error, "winerror", None) != ERROR_PRIVILEGE_NOT_HELD:
                raise
            self.skipTest("this Windows account may not create symlinks")
        with self.assertRaisesRegex(RuntimeError, "symlinks"):
            stage_overlay(self.vendor, self.destination, [], files=DISK)
        self.assertFalse(self.destination.exists())

    def test_inventory_rejects_traversal_and_unlisted_files(self):
        self.write(self.vendor / "unreviewed.txt", "extra")
        with self.assertRaisesRegex(RuntimeError, "not exact"):
            self.stage([])
        self.remove(self.vendor / "unreviewed.txt")
        value = json.loads(self.read_text(self.vendor / "inventory.json"))
        value["files"][0]["path"] = "../escape"
        self.write(self.vendor / "inventory.json", json.dumps(value))
        with self.assertRaisesRegex(RuntimeError, "escapes"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

    def test_boolean_sizes_and_duplicate_manifest_keys_are_not_accepted(self):
        value = json.loads(self.read_text(self.vendor / "inventory.json"))
        previous = json.dumps(value)
        value["files"][0]["bytes"] = True
        self.write(self.vendor / "inventory.json", json.dumps(value))
        with self.assertRaisesRegex(RuntimeError, "identity"):
            self.stage([])
        self.write(self.vendor / "inventory.json", previous)
        raw = self.read_text(self.vendor / "manifest.json")
        self.write(self.vendor / "manifest.json", raw.replace('"schema": 1,', '"schema": 1, "schema": 1,', 1))
        self.seal("manifest.json")
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

    def authority(self):
        entry = next(p for p in self.manifest["packages"] if p["name"] == "dispatch2")
        asset = next(a for a in entry["assets"] if a.get("source_kind") == "linked_authority")
        return entry, asset

    def test_authority_url_and_license_option_are_not_general_allowlists(self):
        entry, asset = self.authority()
        for field, value in [("source_url", "https://www.apache.org.example/LICENSE-2.0.txt"),
                             ("source_url", "https://www.apache.org/licenses/LICENSE-2.0.txt?variant=other"),
                             ("license_option", "MIT"),
                             ("source_kind", "external_url"),
                             ("notice_asset", "overlay/licenses/selectors-0.41.0/NOTICE-MPL-2.0.txt")]:
            with self.subTest(field=field, value=value):
                old = asset.get(field)
                asset[field] = value
                self.save_manifest()
                with self.assertRaises(RuntimeError):
                    self.stage([])
                self.assertFalse(self.exists(self.destination))
                asset[field] = old
        self.save_manifest()

    def test_resealed_authority_substitution_still_fails_reviewed_digest(self):
        _, asset = self.authority()
        raw = self.read(self.vendor / asset["path"]) + b"\nSubstituted terms\n"
        self.write(self.vendor / asset["path"], raw)
        self.seal(asset["path"])
        asset.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                     source_sha256=hashlib.sha256(raw).hexdigest())
        self.save_manifest()
        with self.assertRaisesRegex(RuntimeError, "reviewed text hash"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

    def test_authority_requires_the_link_in_the_verified_version_notice(self):
        entry, _ = self.authority()
        notice = entry["assets"][0]
        raw = self.read(self.vendor / notice["path"]).replace(
            b"[Apache-2.0]: https://www.apache.org/licenses/LICENSE-2.0",
            b"[Apache-2.0]: https://example.invalid/unreviewed")
        self.write(self.vendor / notice["path"], raw)
        self.seal(notice["path"])
        notice.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                      source_sha256=hashlib.sha256(raw).hexdigest())
        self.save_manifest()
        with self.assertRaisesRegex(RuntimeError, "does not link"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

    def test_historical_scope_cannot_expand_or_drop_original_copyright_or_apple_sdk_notice(self):
        entry = next(p for p in self.manifest["packages"] if p["name"] == "objc2")
        asset = entry["supplemental"][0]
        self.assertIn(b"Copyright (c) Steven Sheldon", self.read(self.vendor / asset["path"]))
        for target, field, value in [(entry, "version", "99.0"),
                                     (entry, "declared_license", "Apache-2.0"),
                                     (asset, "source_kind", "same_commit"),
                                     (asset, "provenance_verified", False),
                                     (asset, "legal_review", "approved"),
                                     (asset, "proofs", asset["proofs"][:-1])]:
            with self.subTest(field=field):
                old = target[field]
                target[field] = value
                self.save_manifest()
                with self.assertRaises(RuntimeError):
                    self.stage([])
                self.assertFalse(self.exists(self.destination))
                target[field] = old
        self.save_manifest()

        # Dropping Steven Sheldon's copyright fails even after resealing.
        raw = self.read(self.vendor / asset["path"]).replace(
            b"Copyright (c) Steven Sheldon", b"Copyright (c) <year> <copyright holders>")
        self.write(self.vendor / asset["path"], raw)
        self.seal(asset["path"])
        old_asset = dict(asset)
        asset.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                     source_sha256=hashlib.sha256(raw).hexdigest())
        self.save_manifest()
        with self.assertRaisesRegex(RuntimeError, "Historical original URL or reviewed text hash"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

        # Restore supplemental, then verify dropping Apple SDK notice fails.
        self.write(self.vendor / asset["path"], self.contents[PurePosixPath("repository/licenses/upstream", asset["path"])])
        self.seal(asset["path"])
        asset.clear()
        asset.update(old_asset)
        notice = entry["assets"][0]
        trimmed = self.read(self.vendor / notice["path"]).split(b"## Apple SDKs")[0]
        self.write(self.vendor / notice["path"], trimmed)
        self.seal(notice["path"])
        notice.update(bytes=len(trimmed), sha256=hashlib.sha256(trimmed).hexdigest(),
                      source_sha256=hashlib.sha256(trimmed).hexdigest())
        self.save_manifest()
        with self.assertRaisesRegex(RuntimeError, "current-version MIT notice differs"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

    def test_historical_provenance_proof_digest_cannot_be_altered(self):
        entry = next(p for p in self.manifest["packages"] if p["name"] == "objc2")
        entry["supplemental"][0]["proofs"][0]["sha256"] = "0" * 64
        self.save_manifest()
        with self.assertRaisesRegex(RuntimeError, "Historical provenance"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

    def test_selectors_0_41_source_archive_is_verified_and_required(self):
        result = self.stage([self.selectors_pkg])
        self.assertEqual(result["record"]["matched_packages"], 1)
        source = result["record"]["source_archives"][0]
        archive = self.destination.parent.parent / source["path"]
        self.assertEqual(hashlib.sha256(self.read(archive)).hexdigest(), source["sha256"])
        with tarfile.open(fileobj=io.BytesIO(self.read(archive))) as contents:
            self.assertEqual(len(contents.getmembers()), 21)
        self.remove_tree(self.destination)
        row = self.manifest["source_archives"][0]
        raw = self.read(self.vendor / row["path"]) + b"changed"
        self.write(self.vendor / row["path"], raw)
        row.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        self.seal(row["path"])
        self.save_manifest()
        with self.assertRaisesRegex(RuntimeError, "reviewed exact package"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

    def test_only_jni_may_claim_workspace_license_inheritance(self):
        for name, claim in [("jni-macros", True), ("jni", False)]:
            entry = next(p for p in self.manifest["packages"] if p["name"] == name)
            entry["license_inherited_from_workspace"] = claim
            self.save_manifest()
            with self.assertRaisesRegex(RuntimeError, "parent license package scope"):
                self.stage([])
            self.assertFalse(self.exists(self.destination))
            entry["license_inherited_from_workspace"] = not claim
        self.save_manifest()

    def test_napi_sys_keeps_both_original_mit_copyrights_even_after_resealing(self):
        entry = next(p for p in self.manifest["packages"] if p["name"] == "napi-sys")
        asset = entry["assets"][0]
        previous = self.read(self.vendor / asset["path"])
        self.assertEqual(previous.count(b"MIT License"), 2)
        self.assertIn(b"Copyright (c) 2020-present LongYinan", previous)
        self.assertIn(b"Copyright (c) 2018 GitHub", previous)
        raw = previous.split(b"\nMIT License\n", 1)[0] + b"\n"
        self.write(self.vendor / asset["path"], raw)
        self.seal(asset["path"])
        asset.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                     source_sha256=hashlib.sha256(raw).hexdigest())
        self.save_manifest()
        with self.assertRaisesRegex(RuntimeError, "parent original terms hash"):
            self.stage([])
        self.assertFalse(self.exists(self.destination))

    def test_resealed_forged_commit_cannot_bypass_pin_or_claim_exact_match(self):
        entry = next(p for p in self.manifest["packages"] if p["name"] == "napi-sys")
        forged_commit = "0" * 40
        entry["commit"] = forged_commit
        entry["assets"][0]["source_url"] = f"https://raw.githubusercontent.com/napi-rs/napi-rs/{forged_commit}/LICENSE"
        self.save_manifest()
        with self.assertRaisesRegex(RuntimeError, "commit pin differs"):
            self.stage([])
        with self.assertRaisesRegex(RuntimeError, "commit pin differs"):
            upstream_files(self.repository, files=self.files)
        self.assertFalse(self.exists(self.destination))

    def test_wheel_and_npm_payloads_include_verified_offline_source_and_notices(self):
        files = upstream_files(self.repository, files=self.files)
        source_name = "licenses/upstream/source-archives/selectors-0.41.0.crate"
        self.assertEqual(files[source_name], self.read(self.vendor / "source-archives/selectors-0.41.0.crate"))
        self.assertIn("licenses/upstream/README.md", files)
        self.assertIn("licenses/upstream/manifest.json", files)
        self.assertIn("licenses/upstream/overlay/licenses/objc2-0.6.5/LICENSE.md", files)
        self.assertIn("licenses/upstream/overlay/licenses/napi-sys-3.4.1/LICENSE", files)
        self.assertNotIn("licenses/upstream/inventory.json", files)
        self.assertFalse(any(name.endswith(".html") for name in files))

        source = self.root / "base.whl"
        wheel = self.root / "final.whl"
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("markitai/__init__.py", "fixture")
            archive.writestr("markitai-1.dist-info/RECORD", "markitai/__init__.py,,\nmarkitai-1.dist-info/RECORD,,\n")
        supplement_wheel_licenses(source, wheel, files)
        with zipfile.ZipFile(wheel) as archive:
            for name, raw in files.items():
                self.assertEqual(archive.read("markitai-1.dist-info/licenses/" + name), raw)

        npm = self.root / "module.tgz"
        with tarfile.open(npm, "w:gz", compresslevel=1) as archive:
            for name, raw in files.items():
                member = tarfile.TarInfo("package/" + name)
                member.size = len(raw)
                archive.addfile(member, io.BytesIO(raw))
        verify_node_licenses(npm, files)

        # A distributor cannot silently omit the covered-source copy.
        with tarfile.open(npm, "w:gz", compresslevel=1) as archive:
            for name, raw in files.items():
                if name == source_name:
                    continue
                member = tarfile.TarInfo("package/" + name)
                member.size = len(raw)
                archive.addfile(member, io.BytesIO(raw))
        with self.assertRaises(RuntimeError):
            verify_node_licenses(npm, files)


if __name__ == "__main__":
    unittest.main()
