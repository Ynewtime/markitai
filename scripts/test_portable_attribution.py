"""Real source notices and destructive counterexamples, entirely offline."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import unittest

from portable_attribution import HAYRO_NAMES, LIBWEBP_NAMES, PADDLE_NAMES, RAV1D_NAMES, MAX_FILE, portable_files, stage_portable_files

ROOT = Path(__file__).resolve().parents[1]


class PortableAttributionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for name in ["hayro", "paddleocr", "libwebp", "rav1d"]:
            shutil.copytree(ROOT / "licenses" / name, self.root / "source/licenses" / name)
        self.source = self.root / "source"

    def test_all_real_notices_keep_their_original_bytes(self):
        files = portable_files(self.source)
        expected = ({"licenses/hayro/" + name for name in HAYRO_NAMES} | {"licenses/paddleocr/" + name for name in PADDLE_NAMES}
                    | {"licenses/libwebp/" + name for name in LIBWEBP_NAMES}
                    | {"licenses/rav1d/" + name for name in RAV1D_NAMES})
        self.assertEqual(len(expected), 18)
        self.assertEqual(set(files), expected)
        record = stage_portable_files(self.source, self.root / "package")
        self.assertEqual(set(record), expected)
        for name, content in files.items():
            self.assertEqual(content, (ROOT / name).read_bytes())
            self.assertEqual((self.root / "package" / name).read_bytes(), content)
            self.assertEqual(record[name], {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
        self.assertFalse(any(name.endswith(".onnx") for name in files))
        with self.assertRaises(FileExistsError):
            stage_portable_files(self.source, self.root / "package")

    def test_libwebp_notices_are_the_vendored_release_files(self):
        upstream = json.loads((ROOT / "vendor/libwebp/UPSTREAM.json").read_text(encoding="utf-8"))
        recorded = {item["path"]: item["sha256"] for item in upstream["copied_files"]}
        for name in ["COPYING", "PATENTS"]:
            content = (ROOT / "licenses/libwebp" / name).read_bytes()
            self.assertEqual(content, (ROOT / "vendor/libwebp" / name).read_bytes())
            self.assertEqual(hashlib.sha256(content).hexdigest(), recorded[name])

    def test_rav1d_notices_are_the_vendored_files(self):
        upstream = json.loads((ROOT / "vendor/rav1d/UPSTREAM.json").read_text(encoding="utf-8"))
        recorded = {item["path"]: item["upstream_sha256"] for item in upstream["copied_files"]}
        for name in ["COPYING", "LICENSE-dav1d-rs"]:
            content = (ROOT / "licenses/rav1d" / name).read_bytes()
            self.assertEqual(content, (ROOT / "vendor/rav1d" / name).read_bytes())
        copying = (ROOT / "licenses/rav1d/COPYING").read_bytes()
        self.assertEqual(hashlib.sha256(copying).hexdigest(), recorded["COPYING"])

    def test_each_missing_notice_is_rejected(self):
        for relative in portable_files(self.source):
            path = self.source / relative
            content = path.read_bytes()
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                portable_files(self.source)
            path.write_bytes(content)

    def test_same_length_license_damage_is_rejected(self):
        for name in ["PaddleOCR-LICENSE", "RapidOCR-LICENSE", "qppocr-LICENSE-APACHE",
                     "qppocr-NOTICE", "malloc_buf-LICENSE-MIT"]:
            path = self.source / "licenses/paddleocr" / name
            original = path.read_bytes()
            path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            with self.assertRaisesRegex(RuntimeError, "bytes differ"):
                portable_files(self.source)
            path.write_bytes(original)

    def test_manifest_cannot_change_the_license_inventory(self):
        path = self.source / "licenses/paddleocr/provenance.json"
        original = json.loads(path.read_bytes())
        for key in ["licenses", "engine_notices"]:
            rest = original[key][1:]
            for replacement in [[], original[key] * 2, [rest[0], *rest],
                                [{"file": "../outside"}, *rest], [{"file": []}, *rest]]:
                changed = {**original, key: replacement}
                path.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    portable_files(self.source)

    def test_oversized_and_nonregular_notices_are_rejected(self):
        path = self.source / "licenses/hayro/CGATS_LICENSE.txt"
        path.write_bytes(b"x" * (MAX_FILE + 1))
        with self.assertRaisesRegex(RuntimeError, "bounded regular"):
            portable_files(self.source)
        path.unlink()
        path.mkdir()
        with self.assertRaisesRegex(RuntimeError, "bounded regular"):
            portable_files(self.source)

    def test_redirected_file_and_directory_are_rejected(self):
        path = self.source / "licenses/hayro/CMAP_LICENSE.txt"
        external = self.root / "outside"
        external.write_bytes(path.read_bytes())
        path.unlink()
        try:
            path.symlink_to(external)
        except OSError as error:
            self.skipTest(f"This host cannot create a test symlink: {error}")
        with self.assertRaisesRegex(RuntimeError, "bounded regular"):
            portable_files(self.source)
        path.unlink()
        path.write_bytes(external.read_bytes())
        shutil.move(self.source / "licenses/hayro", self.root / "external-notices")
        (self.source / "licenses/hayro").symlink_to(self.root / "external-notices", target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "ordinary source directories"):
            portable_files(self.source)
        self.assertEqual(external.read_bytes(), (ROOT / "licenses/hayro/CMAP_LICENSE.txt").read_bytes())


if __name__ == "__main__":
    unittest.main()
