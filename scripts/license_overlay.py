"""Validate and archive reviewed local upstream notices without network access.

A full text and a license notice are deliberately different states. Reviewed
historical originals can supply full terms while retaining historical provenance.
Hash checks do not establish the legal sufficiency of a distribution.
"""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile

MAX_FILE = 16 * 1024 * 1024
MAX_TOTAL = 32 * 1024 * 1024
MAX_FILES = 512


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise RuntimeError("Duplicate license evidence JSON key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs)


def _relative(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise RuntimeError("Invalid license evidence path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/")):
        raise RuntimeError("License evidence path escapes its directory")
    return path


def _check_identity(raw, expected, message="License evidence byte identity differs"):
    if type(expected) is not dict:
        raise RuntimeError("Invalid license evidence identity")
    size, digest = expected.get("bytes"), expected.get("sha256")
    if type(size) is not int or size < 0 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise RuntimeError("Invalid license evidence identity")
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError(message)


def _read(root, name, expected=None):
    relative = _relative(name)
    path = root
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("License evidence root must be a real directory")
    for part in relative.parts:
        path /= part
        if path.is_symlink():
            raise RuntimeError("License evidence must not contain symlinks")
    if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_size > MAX_FILE:
        raise RuntimeError("License evidence must be a bounded regular file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise RuntimeError("License evidence file exceeds its bound")
    if expected is not None:
        _check_identity(raw, expected)
    return raw


def _listing(root):
    """`{relative posix path: (path, size)}` for every file under `root`, from one walk.

    Symlinks and special files fail before anything is read. On Windows the
    type and size come with the directory listing, so no file is opened for
    its metadata (each stat there opens the file).
    """
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("License evidence root must be a real directory")
    files, pending, seen = {}, [(root, "")], 0
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                seen += 1
                # A Windows junction redirects like a symlink (Python 3.12+ names it).
                if seen > MAX_FILES * 4 or entry.is_symlink() or getattr(entry, "is_junction", bool)():
                    raise RuntimeError("License evidence must not contain symlinks or excessive entries")
                name = prefix + entry.name
                if entry.is_dir(follow_symlinks=False):
                    pending.append((entry.path, name + "/"))
                elif entry.is_file(follow_symlinks=False):
                    files[name] = (Path(entry.path), entry.stat(follow_symlinks=False).st_size)
                else:
                    raise RuntimeError("License evidence contains a special file")
    return files


class Disk:
    """Where `stage_overlay` reads evidence and package sources, and writes its copy.

    Packaging always uses the disk. The tests pass an object with the same
    methods that keeps the files in memory: on Windows every file operation
    is slow, and counterexamples each read the whole tree.
    """

    def exists(self, path):
        return path.exists() or path.is_symlink()

    def listing(self, root):
        """`{relative posix path: (key, size)}`, as `_listing`."""
        return _listing(root)

    def read(self, key):
        with key.open("rb") as stream:
            return stream.read(MAX_FILE + 1)

    def package(self, directory, name):
        return _read(directory, name)

    def write_new(self, path, raw):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)


DISK = Disk()


def _read_listed(files, listing, name, expected=None):
    """`_read` for a file `listing` names: bounded, then checked against `expected`."""
    listed = listing.get(str(_relative(name)))
    if listed is None or listed[1] > MAX_FILE:
        raise RuntimeError("License evidence must be a bounded regular file")
    raw = files.read(listed[0])
    if len(raw) > MAX_FILE:
        raise RuntimeError("License evidence file exceeds its bound")
    if expected is not None:
        _check_identity(raw, expected)
    return raw


def _repo(value):
    if not isinstance(value, str) or not value.startswith("https://github.com/"):
        raise RuntimeError("Unsupported upstream evidence repository")
    repo = value.removeprefix("https://github.com/").rstrip("/").removesuffix(".git")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise RuntimeError("Invalid upstream evidence repository")
    return repo


# Only these reviewed package identities may add externally hosted license terms.
_AUTHORITY_TERMS = {
    "Apache-2.0": {
        "url": "https://www.apache.org/licenses/LICENSE-2.0.txt",
        "sha256": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
        "link": b"[Apache-2.0]: https://www.apache.org/licenses/LICENSE-2.0",
        "repository": "madsmtm/objc2",
        "packages": {
            ("dispatch2", "0.3.1", "8852b424193ca41602281b3d7540d7c8ed51e49a"),
            ("objc2-core-foundation", "0.3.2", "7b1abfd750a2cacaea71d6a56ecfb83cb7de560b"),
            ("objc2-core-graphics", "0.3.2", "7b1abfd750a2cacaea71d6a56ecfb83cb7de560b"),
            ("objc2-image-io", "0.3.2", "7b1abfd750a2cacaea71d6a56ecfb83cb7de560b"),
            ("objc2-vision", "0.3.2", "7b1abfd750a2cacaea71d6a56ecfb83cb7de560b"),
        },
    },
    "MPL-2.0": {
        "url": "https://www.mozilla.org/media/MPL/2.0/index.f75d2927d3c1.txt",
        "sha256": "3f3d9e0024b1921b067d6f7f88deb4a60cbe7a78e76c64e3f1d7fc3b779b9d04",
        "link": b"https://mozilla.org/MPL/2.0/",
        "repository": "servo/stylo",
        "packages": {
            ("selectors", "0.41.0", "34d25f741765a0bdb894f8271852e633299352d8"),
        },
    },
}

_MIT_ORIGINAL_URL = "https://raw.githubusercontent.com/madsmtm/objc2/9961247c1a82027d6edbe6c516011b1363b9354c/LICENSE.txt"
_MIT_ORIGINAL_SHA = "e353f37b12aefbb9f9b29490e837cfee05d9bda70804b3562839a3285c1df1e5"
_OBJC2_NOTICE_SHA = "7f976f7e9cb2d87df7230606feb932c3f21ac0e664045a775b600046ff850c54"
_MIT_TARGETS = {
    ("objc2", "0.6.5"): "d7d2fa23ceaa5e6096c923b081040e5d81b3b9df",
    ("objc2-encode", "4.1.0"): "8d214f5477365ffcbcbb7de058c86ed9a518efb7",
    ("objc2-foundation", "0.3.2"): "7b1abfd750a2cacaea71d6a56ecfb83cb7de560b",
}
_MIT_PROOFS = {
    "https://github.com/madsmtm/objc2/commits/8d214f5477365ffcbcbb7de058c86ed9a518efb7/LICENSE.txt": "7e2a1cacb6d5c7bd3d1b900f1e0d9b2e1d216ae72e35308b92cb1b2d4720b5a1",
    "https://github.com/madsmtm/objc2/commit/cfb199226661ec6e4939fcd7cd7531b3c5453076.patch": "b4ecc7d6db95a78e1cf777636049b4a9156783f326edf016a1461b24c84d1872",
    "https://github.com/madsmtm/objc2/commit/9961247c1a82027d6edbe6c516011b1363b9354c.patch": "13127f39976ceecdadb86870d2448867fba8601ad21a376724f242fbd67e86fb",
    "https://github.com/madsmtm/objc2/commits/7b1abfd750a2cacaea71d6a56ecfb83cb7de560b/LICENSE.txt": "c6f9c6ceb29e8ed65a569cd0930b5b4cbb038a9fcdcdfdc0977b0e07913f3b4f",
    "https://github.com/madsmtm/objc2/commits/d7d2fa23ceaa5e6096c923b081040e5d81b3b9df/LICENSE.txt": "1f1f3b98091bf9f61ad2ea4b73a205fff845661cfcc866a72d85f3e99d48c58e",
}

# Weak-copyleft (MPL-2.0) covered-source archive kept offline for distribution.
_SOURCE_ARCHIVES = {
    ("selectors", "0.41.0", "34d25f741765a0bdb894f8271852e633299352d8"): {
        "sha256": "8322aebea94a6cc288ff884e8a49bdbceef60206c400c6c46d22e62fc4fd91a6",
        "path_in_vcs": "selectors",
        "members": 21,
    },
}

# Independently pinned identity for EVERY reviewed package in licenses/upstream/manifest.json
# keyed by (name, version) so resealing manifest.json with a forged commit, URL, or evidence
# digest cannot bypass pinning or fabricate exact-commit matches.
_PINNED_PACKAGES = {
    ("alloc-stdlib", "0.2.4"): {
        "commit": "ae42d22078b98549e987d2f03d12df7b984fde47",
        "path_in_vcs": "alloc-stdlib",
        "repository": "dropbox/rust-alloc-no-stdlib",
        "declared_license": "BSD-3-Clause",
        "terms": {"LICENSE": "c0c56f26d9c051cac4d200c34c84e7ae9aaa853e01a982a1df08b09931e518ae"},
        "package_manifest_sha256": "77cff698112ee833c7c2e2b42c2b51677502ee04ca4a0c213155e3494a80fec3",
        "vcs_sha256": "5d07554db80324e6f09a3074928e6ae0e7cea58248f4c1db3f32d9ce0ec85efb",
    },
    ("dispatch2", "0.3.1"): {
        "commit": "8852b424193ca41602281b3d7540d7c8ed51e49a",
        "path_in_vcs": "crates/dispatch2",
        "repository": "madsmtm/objc2",
        "declared_license": "Zlib OR Apache-2.0 OR MIT",
        "license_inherited_from_workspace": True,
        "package_manifest_sha256": "f6aeef4bfe348b9e65e33db2bfb079be4149f9ab0f4b0b3bf3f5d04c144545af",
        "vcs_sha256": "26f5e6d699ba3ce13b8eea253ad7a7f7feb9345e9da3c01bb9b9bd911a6a7dba",
    },
    ("objc2-core-foundation", "0.3.2"): {
        "commit": "7b1abfd750a2cacaea71d6a56ecfb83cb7de560b",
        "path_in_vcs": "framework-crates/objc2-core-foundation",
        "repository": "madsmtm/objc2",
        "declared_license": "Zlib OR Apache-2.0 OR MIT",
        "license_inherited_from_workspace": True,
        "version_inherited_from_workspace": True,
        "package_manifest_sha256": "44cd6a4440c3ea1ba85df240ab9b9e7a95da3a5873ce623ac426ac5acfbe507f",
        "vcs_sha256": "1c1a87985a2bd25015f5e2413f4041379bea0172b2fce88dae3e6482b50aab26",
    },
    ("objc2-core-graphics", "0.3.2"): {
        "commit": "7b1abfd750a2cacaea71d6a56ecfb83cb7de560b",
        "path_in_vcs": "framework-crates/objc2-core-graphics",
        "repository": "madsmtm/objc2",
        "declared_license": "Zlib OR Apache-2.0 OR MIT",
        "license_inherited_from_workspace": True,
        "version_inherited_from_workspace": True,
        "package_manifest_sha256": "8156455095991b7501f4fa30bdf29c5a541a41e3c479558e757932b07d0b16d1",
        "vcs_sha256": "264ea4e6453d508410c33c7e5c05ef71f067cac56efc06603862b36d1fe5dfc3",
    },
    ("objc2-encode", "4.1.0"): {
        "commit": "8d214f5477365ffcbcbb7de058c86ed9a518efb7",
        "path_in_vcs": "crates/objc2-encode",
        "repository": "madsmtm/objc2",
        "declared_license": "MIT",
        "package_manifest_sha256": "12972b1faf213492f9e78226f23642c461284b739f7be5437d9401465a2869a6",
        "vcs_sha256": "b23c761215887d90ac44e18b18c8b386f93139c65a4a14f110e22405830cb3f1",
    },
    ("objc2-foundation", "0.3.2"): {
        "commit": "7b1abfd750a2cacaea71d6a56ecfb83cb7de560b",
        "path_in_vcs": "framework-crates/objc2-foundation",
        "repository": "madsmtm/objc2",
        "declared_license": "MIT",
        "version_inherited_from_workspace": True,
        "package_manifest_sha256": "71158540d55a9b5ce073c856347f0ed1e0e71f4210cfb48a82b1f0e505ba6a50",
        "vcs_sha256": "de34f3c84d7cb1cafcedb4e83b7efdd64047872566827477b954f8a853536bb1",
    },
    ("objc2-image-io", "0.3.2"): {
        "commit": "7b1abfd750a2cacaea71d6a56ecfb83cb7de560b",
        "path_in_vcs": "framework-crates/objc2-image-io",
        "repository": "madsmtm/objc2",
        "declared_license": "Zlib OR Apache-2.0 OR MIT",
        "license_inherited_from_workspace": True,
        "version_inherited_from_workspace": True,
        "package_manifest_sha256": "250d26341e336c569ebefd4cc61efdde1fb3f519afec9764485ad4fc6b75bb2e",
        "vcs_sha256": "583b666cbc15ad0671d5b1d819af352ac817f6e5293d019df09e45ad31dde6a7",
    },
    ("objc2-vision", "0.3.2"): {
        "commit": "7b1abfd750a2cacaea71d6a56ecfb83cb7de560b",
        "path_in_vcs": "framework-crates/objc2-vision",
        "repository": "madsmtm/objc2",
        "declared_license": "Zlib OR Apache-2.0 OR MIT",
        "license_inherited_from_workspace": True,
        "version_inherited_from_workspace": True,
        "package_manifest_sha256": "52f2acd216b057c7905ce1d71ac08d05baa125df96fefc6492f3e0e5e68a6a5a",
        "vcs_sha256": "61fac1dc7e1ea63f2a153ba80353ec96a26ee5a278cbb5a321b57c5fe0636a22",
    },
    ("selectors", "0.41.0"): {
        "commit": "34d25f741765a0bdb894f8271852e633299352d8",
        "path_in_vcs": "selectors",
        "repository": "servo/stylo",
        "declared_license": "MPL-2.0",
        "package_manifest_sha256": "83a81d4b9309f7a2eefa9e2309c30d131b18e2d6737a2057bcb1583f2a465fb3",
        "vcs_sha256": "f226a170c11137299dda27987268e283b50c60c35fd07fbc20c335911d716bc9",
    },
    ("napi-sys", "3.4.1"): {
        "commit": "d9cb526c15e63ba30e06b4d169068c9854180595",
        "path_in_vcs": "crates/sys",
        "repository": "napi-rs/napi-rs",
        "declared_license": "MIT",
        "terms": {"LICENSE": "3f1ce66533302df3a32edbfdfc0b78f0dd34659e4c1f5817162e5ea3c2297215"},
        "package_manifest_sha256": "82b7eef9b33624a95256db45c4736805c2a77ae37319c34a4b0286c87694ae10",
        "vcs_sha256": "2a3eb2bd1135dbf07a332c93f714fc0ccf768187c7ece05d35009c3ccebb54fc",
    },
    ("heifer", "0.2.0"): {
        "commit": "515c7a7fd67599c29b4e52e8b77fbc0674f7f24e",
        "path_in_vcs": "crates/heifer",
        "repository": "HarpeLm/Heifer",
        "declared_license": "MIT OR Apache-2.0",
        "license_inherited_from_workspace": True,
        "version_inherited_from_workspace": True,
        "terms": {
            "LICENSE-MIT": "fea27f8faa7a178621d21d677ff89532776b7ba9292939085914bb6639f33fb1",
            "LICENSE-APACHE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
        },
        "package_manifest_sha256": "890a44aab1c0f3166f0384b92faa130c1817a94fd3b320cb88c75250fb5193dd",
        "vcs_sha256": "c134c325f688540ea4b5f2dfd7097c5fa389e0caef5a0ce6d62beb7556311a27",
    },
    ("atomig-macro", "0.4.0"): {
        "commit": "abd42e50a6a1b0615505189a780fcb5da19d7385",
        "path_in_vcs": "atomig-macro",
        "repository": "LukasKalbertodt/atomig",
        "declared_license": "MIT/Apache-2.0",
        "terms": {
            "LICENSE-MIT": "6f54826bbf67526f2d41937c1904ae2de63ef5707b80c68deadbf073b5669c40",
            "LICENSE-APACHE": "8173d5c29b4f956d532781d2b86e4e30f83e6b7878dce18c919451d6ba707c90",
        },
        "package_manifest_sha256": "376fabdd7a9edbaad7aef35443688f75ad61baa610ee5d4126e5a4a7c65f1db2",
        "vcs_sha256": "f96c4373958f2482c91689a55077b16877cbacf21f916721d4814defeb7e796b",
    },
    ("alloc-stdlib", "0.3.0"): {
        "commit": "0a81fd6928ea3b33c8cd484aa4575d50ffb98012",
        "path_in_vcs": "alloc-stdlib",
        "repository": "dropbox/rust-alloc-no-stdlib",
        "declared_license": "BSD-3-Clause",
        "terms": {"LICENSE": "c0c56f26d9c051cac4d200c34c84e7ae9aaa853e01a982a1df08b09931e518ae"},
        "package_manifest_sha256": "13c6e8d5ec2e75ae6b66542498e049e1100e71ef25e29ccb9cb083b40d6279ea",
        "vcs_sha256": "2bfc044805e0e75273a7e4d06c9d72f4e029a6cb926e4645c382bde160ecfd95",
    },
    ("jni", "0.22.4"): {
        "commit": "5ae9458a4ec44c5318f37ddc7569c1d4ae8a69e7",
        "path_in_vcs": "crates/jni",
        "repository": "jni-rs/jni-rs",
        "declared_license": "MIT OR Apache-2.0",
        "terms": {
            "LICENSE-MIT": "fea1d5bf3dd71605ce5d7d2ff695c1837e914c77195e523a86b5391716477960",
            "LICENSE-APACHE": "a60eea817514531668d7e00765731449fe14d059d3249e0bc93b36de45f759f2",
        },
        "license_inherited_from_workspace": True,
        "package_manifest_sha256": "420d0c6c04c3579946386ceea541bf5dd5f564b6b190e76568cce83bad0b9db3",
        "vcs_sha256": "0619bb2725fac7b26a1935d1379d5eea7427eb987731a982500389de5efd5b8b",
    },
    ("jni-macros", "0.22.4"): {
        "commit": "33045a124105c939d1e2cbdcb5a39e5d868ffa03",
        "path_in_vcs": "crates/jni-macros",
        "repository": "jni-rs/jni-rs",
        "declared_license": "MIT OR Apache-2.0",
        "terms": {
            "LICENSE-MIT": "fea1d5bf3dd71605ce5d7d2ff695c1837e914c77195e523a86b5391716477960",
            "LICENSE-APACHE": "a60eea817514531668d7e00765731449fe14d059d3249e0bc93b36de45f759f2",
        },
        "package_manifest_sha256": "cfa3ca54bc23baa582a42df863f397debe8c4312a80ead221e8e049b834f93b5",
        "vcs_sha256": "5b271175fb5d736bf6e71f696a8829f37c6c00391065111526d7e43fdeb537e1",
    },
    ("jni-sys-macros", "0.4.1"): {
        "commit": "64d77b7a5f119d7b55b4e2c169a4668067ff59e6",
        "path_in_vcs": "jni-sys-macros",
        "repository": "jni-rs/jni-sys",
        "declared_license": "MIT OR Apache-2.0",
        "terms": {
            "LICENSE-MIT": "1d85bd754b04ceec93e98e890edd1fa3c6a22e81bcb32135806beeccefa51cd1",
            "LICENSE-APACHE": "c6596eb7be8581c18be736c846fb9173b69eccf6ef94c5135893ec56bd92ba08",
        },
        "package_manifest_sha256": "6501ef93eff9b37ab65ec846bd06992d79cc28d8ef1f02f13b0488ff441ed90a",
        "vcs_sha256": "1824b83bc25a1e245bcb97a6503105bfe07078a47cddc924c6b7db91e8852f45",
    },
    ("objc2", "0.6.5"): {
        "commit": "d7d2fa23ceaa5e6096c923b081040e5d81b3b9df",
        "path_in_vcs": "crates/objc2",
        "repository": "madsmtm/objc2",
        "declared_license": "MIT",
        "package_manifest_sha256": "4a1e1561612efc4a8aea4dd574c781f6215fa5416696425227558fc782353cba",
        "vcs_sha256": "5f7c8e095d3933c477ff1f71021b551cbfe497a62346a1dc8615debd9846e257",
    },
    ("rustls-platform-verifier-android", "0.2.0"): {
        "commit": "252e25161a91af476cbea620e29d277592d27ec7",
        "path_in_vcs": "android-release-support",
        "repository": "rustls/rustls-platform-verifier",
        "declared_license": "MIT OR Apache-2.0",
        "terms": {
            "LICENSE-MIT": "1c7cf76689c837a68ed8d704994e52a0f2940c087958f860d17f3186afbdcc0c",
            "LICENSE-APACHE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        },
        "package_manifest_sha256": "e78f460d378e8fbf3cb90e96a249c8d23cd7cfc97e83cd7b95d979472de4adad",
        "vcs_sha256": "f9de66ae77438abeb19e82916812a0266cfdbcd6a8b1ca0404f5f167daf0a43e",
    },
}


def _same_commit_source(asset, raw, entry, repo, commit, published_sources):
    prefix = f"https://raw.githubusercontent.com/{repo}/{commit}/"
    url = asset.get("source_url")
    if not isinstance(url, str) or not url.startswith(prefix) or len(url) <= len(prefix):
        raise RuntimeError("License source URL is outside the attributed commit")
    relative = str(_relative(url[len(prefix):]))
    bounds = asset.get("source_byte_range")
    if bounds is not None:
        start, end = bounds.get("start_inclusive"), bounds.get("end_exclusive")
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise RuntimeError("Invalid license notice byte range")
        identity = (entry["name"], entry["version"], commit)
        members = published_sources.get(identity)
        if members is None:
            raise RuntimeError("Byte-ranged license notice requires its verified source archive")
        subpath = relative
        if entry["path_in_vcs"] and subpath.startswith(entry["path_in_vcs"] + "/"):
            subpath = subpath[len(entry["path_in_vcs"]) + 1:]
        full = members.get(f"{entry['name']}-{entry['version']}/{subpath}")
        if full is None or hashlib.sha256(full).hexdigest() != asset.get("source_sha256"):
            raise RuntimeError("License source URL or hash differs")
        if end > len(full) or full[start:end] != raw:
            raise RuntimeError("License asset differs from its upstream source bytes")
        return
    if hashlib.sha256(raw).hexdigest() != asset.get("source_sha256"):
        raise RuntimeError("License source URL or hash differs")


def _linked_terms(asset, raw, entry, recorded, repo, commit, published_sources):
    option = asset.get("license_option")
    authority = _AUTHORITY_TERMS.get(option)
    identity = (entry["name"], entry["version"], commit)
    if (authority is None or repo != authority["repository"] or identity not in authority["packages"]
            or option not in entry["declared_license"].split(" OR ")
            or entry["complete_license_options_present"] != [option]
            or asset["content_kind"] != "full_license_text"):
        raise RuntimeError("Unreviewed linked license authority or package")
    notices = [row for row in entry["assets"] if row["path"] == asset.get("notice_asset")]
    if (len(notices) != 1 or notices[0].get("source_kind", "same_commit") != "same_commit"
            or notices[0]["content_kind"] != "notice_only"):
        raise RuntimeError("Linked license requires its exact-version notice")
    notice = recorded(notices[0])
    _same_commit_source(notices[0], notice, entry, repo, commit, published_sources)
    if authority["link"] not in notice:
        raise RuntimeError("Exact-version notice does not link this license authority")
    if (asset["source_url"] != authority["url"] or asset["source_sha256"] != authority["sha256"]
            or hashlib.sha256(raw).hexdigest() != authority["sha256"]):
        raise RuntimeError("Linked authority URL or reviewed text hash differs")


def _historical_terms(asset, raw, entry, recorded, repo, commit, published_sources):
    if (repo != "madsmtm/objc2" or _MIT_TARGETS.get((entry["name"], entry["version"])) != commit
            or entry["declared_license"] != "MIT" or entry["content_kind"] != "full_license_text"
            or entry["complete_license_options_present"] != ["MIT"]
            or asset.get("source_kind") != "historical_notice"
            or asset.get("provenance_verified") is not True
            or asset.get("legal_review") != "not_performed"
            or asset.get("content_kind") != "full_license_text"):
        raise RuntimeError("Historical license terms require their reviewed scope and provenance")
    # The current pinned release still declares MIT. Keeping its whole original
    # notice also preserves the upstream Apple SDK discussion without resolving it.
    notices = [row for row in entry["assets"]
               if row.get("source_kind", "same_commit") == "same_commit"
               and row.get("content_kind") == "notice_only"]
    if len(notices) != 1:
        raise RuntimeError("Historical terms require their exact-version MIT notice")
    notice = recorded(notices[0])
    _same_commit_source(notices[0], notice, entry, repo, commit, published_sources)
    if hashlib.sha256(notice).hexdigest() != _OBJC2_NOTICE_SHA:
        raise RuntimeError("Historical terms current-version MIT notice differs")
    if (asset["source_url"] != _MIT_ORIGINAL_URL or asset["source_sha256"] != _MIT_ORIGINAL_SHA
            or hashlib.sha256(raw).hexdigest() != _MIT_ORIGINAL_SHA):
        raise RuntimeError("Historical original URL or reviewed text hash differs")
    expected = {
        "https://github.com/madsmtm/objc2/commits/" + commit + "/LICENSE.txt",
        "https://github.com/madsmtm/objc2/commit/cfb199226661ec6e4939fcd7cd7531b3c5453076.patch",
        "https://github.com/madsmtm/objc2/commit/9961247c1a82027d6edbe6c516011b1363b9354c.patch",
    }
    proofs = asset.get("proofs", [])
    if type(proofs) is not list or len(proofs) != 3 or {p.get("source_url") for p in proofs} != expected:
        raise RuntimeError("Historical supplement requires its target-anchored provenance")
    for proof in proofs:
        if proof.get("sha256") != _MIT_PROOFS[proof["source_url"]]:
            raise RuntimeError("Historical provenance differs from reviewed upstream bytes")


# Members of reviewed source archives by the archive's SHA-256: the bytes were
# checked against the reviewed digest before parsing, so a digest names one
# parse. Repeated staging in one process (tests, packaging) unpacks each once.
_PARSED_ARCHIVES = {}


def _archive_members(raw, label, limit):
    """`{member name: bytes}` of a reviewed .crate, bounded; never extracts paths."""
    key = (hashlib.sha256(raw).hexdigest(), label, limit)
    if key in _PARSED_ARCHIVES:
        return dict(_PARSED_ARCHIVES[key])
    # Fixed compressed digest bounds all archive members. Never extract paths.
    members, total = {}, 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for member in archive:
            name = str(_relative(member.name))
            if (not member.isreg() or not name.startswith(label + "/")
                    or name in members or len(members) >= limit
                    or not 0 <= member.size <= MAX_FILE):
                raise RuntimeError("Source archive has unreviewed members")
            total += member.size
            if total > MAX_TOTAL:
                raise RuntimeError("Source archive exceeds its bound")
            body = archive.extractfile(member).read(MAX_FILE + 1)
            if len(body) != member.size:
                raise RuntimeError("Source archive member size differs")
            members[name] = body
    _PARSED_ARCHIVES[key] = dict(members)
    return members


def _source_archives(manifest, recorded):
    records = manifest.get("source_archives", [])
    if type(records) is not list or len(records) > len(_SOURCE_ARCHIVES):
        raise RuntimeError("Unreviewed source archive inventory")
    by_identity = {(p["name"], p["version"], p["commit"]): p for p in manifest["packages"]}
    expected = set(by_identity) & set(_SOURCE_ARCHIVES)
    result, sources = [], {}
    for row in records:
        raw = recorded(row)
        identity = (row.get("package"), row.get("version"), row.get("commit"))
        reviewed = _SOURCE_ARCHIVES.get(identity)
        label = f"{row.get('package')}-{row.get('version')}"
        if (reviewed is None or identity not in expected or identity in sources
                or row.get("path") != f"source-archives/{label}.crate"
                or row.get("source_url") != f"https://static.crates.io/crates/{row.get('package')}/{label}.crate"
                or hashlib.sha256(raw).hexdigest() != reviewed["sha256"]):
            raise RuntimeError("Source archive is not the reviewed exact package")
        members = _archive_members(raw, label, reviewed["members"])
        if len(members) != reviewed["members"]:
            raise RuntimeError("Source archive version differs from license evidence")
        pub_ev = by_identity[identity].get("published_evidence")
        if type(pub_ev) is not dict:
            raise RuntimeError("Missing exact-version package evidence")
        for name in [".cargo_vcs_info.json", "Cargo.toml.orig"]:
            member_bytes = members.get(label + "/" + name)
            if member_bytes is None:
                raise RuntimeError("Source archive version differs from license evidence")
            _check_identity(member_bytes, pub_ev.get(name), "Source archive version differs from license evidence")
        vcs = _json(members[label + "/.cargo_vcs_info.json"])
        if vcs.get("git", {}).get("sha1") != row["commit"] or vcs.get("path_in_vcs") != reviewed["path_in_vcs"]:
            raise RuntimeError("Source archive VCS differs from reviewed package")
        sources[identity] = members
        result.append(row)
    if set(sources) != expected:
        raise RuntimeError("Reviewed source archive inventory is incomplete")
    return result, sources


def stage_overlay(source, destination, packages, files=DISK):
    """Return matching package text records; copy the complete verified evidence.

    Missing optional overlays leave the original source-only collector intact.
    A present but corrupt overlay fails closed before any evidence is copied.
    """
    destination = Path(destination)
    result, data = _verified_overlay(source, destination, packages, files)
    for name, raw in sorted(data.items()):
        files.write_new(destination / name, raw)
    return result


def _verified_overlay(source, destination, packages, files=DISK):
    """`stage_overlay`'s records and the verified files it copies, `{relative path: bytes}`."""
    source, destination = Path(source), Path(destination)
    if not files.exists(source):
        return {"packages": {}, "record": {"status": "absent"}}, {}
    # One walk lists the tree; no symlink or special file anywhere in it is read.
    listing = files.listing(source)
    raw_inventory = _read_listed(files, listing, "inventory.json")
    inventory = _json(raw_inventory)
    if inventory.get("schema") != 1 or type(inventory.get("files")) is not list or len(inventory["files"]) > MAX_FILES:
        raise RuntimeError("Invalid license evidence inventory")
    data, identities, total = {}, {}, 0
    for entry in inventory["files"]:
        name = str(_relative(entry["path"]))
        if name in data or name == "inventory.json":
            raise RuntimeError("Duplicate or recursive license evidence inventory")
        data[name] = _read_listed(files, listing, name, entry)
        identities[name] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
        total += len(data[name])
        if total > MAX_TOTAL:
            raise RuntimeError("License evidence total exceeds its bound")
    if set(listing) != set(data) | {"inventory.json"}:
        raise RuntimeError("License evidence inventory is not exact")

    def recorded(entry):
        name = str(_relative(entry["path"]))
        if name not in data or identities[name] != {key: entry[key] for key in ["bytes", "sha256"]}:
            raise RuntimeError("License manifest identity differs from its inventory")
        return data[name]

    manifest = _json(data["manifest.json"])
    if manifest.get("schema") != 1 or type(manifest.get("packages")) is not list or len(manifest["packages"]) > MAX_FILES:
        raise RuntimeError("Invalid license overlay manifest")
    source_archives, published_sources = _source_archives(manifest, recorded)
    available = {package["id"]: package for package in packages}
    matched, all_ids, all_assets = {}, set(), set()
    exact_matches = 0
    for entry in manifest["packages"]:
        key = entry["id"]
        if key in all_ids:
            raise RuntimeError("Duplicate license overlay package")
        all_ids.add(key)
        repo, commit = _repo(entry["repository"]), entry["commit"]
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise RuntimeError("License overlay requires an exact upstream commit")
        path = entry["path_in_vcs"]
        if path:
            _relative(path)
        if entry.get("package_manifest_matches_published_original") is not True:
            raise RuntimeError("Upstream package manifest differs from published original")
        pub_ev = entry.get("published_evidence")
        if type(pub_ev) is not dict or set(pub_ev) != {".cargo_vcs_info.json", "Cargo.toml.orig"}:
            raise RuntimeError("Missing exact-version package evidence")
        for req_name in [".cargo_vcs_info.json", "Cargo.toml.orig"]:
            meta = pub_ev[req_name]
            if (type(meta) is not dict or type(meta.get("bytes")) is not int or meta["bytes"] < 0
                    or not isinstance(meta.get("sha256"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", meta["sha256"])):
                raise RuntimeError("Invalid license evidence identity")

        reviewed = _PINNED_PACKAGES.get((entry["name"], entry["version"]))
        if reviewed is None:
            raise RuntimeError(f"Unpinned license overlay package: {entry['name']}@{entry['version']}")
        if (commit != reviewed["commit"] or repo != reviewed["repository"] or path != reviewed["path_in_vcs"]
                or key != f"registry+https://github.com/rust-lang/crates.io-index#{entry['name']}@{entry['version']}"
                or entry["declared_license"] != reviewed["declared_license"]
                or entry.get("license_inherited_from_workspace")
                is not reviewed.get("license_inherited_from_workspace", False)
                or entry.get("version_inherited_from_workspace")
                is not reviewed.get("version_inherited_from_workspace", False)
                or pub_ev["Cargo.toml.orig"]["sha256"] != reviewed["package_manifest_sha256"]
                or pub_ev[".cargo_vcs_info.json"]["sha256"] != reviewed["vcs_sha256"]):
            raise RuntimeError("Reviewed parent license package scope or commit pin differs")
        if "terms" in reviewed:
            expected_options = re.split(r"\s+OR\s+|/", reviewed["declared_license"])
            if (entry["complete_license_options_present"] != expected_options
                    or len(entry["assets"]) != len(reviewed["terms"])):
                raise RuntimeError("Reviewed parent license package scope differs")
            seen_terms = {}
            for asset in entry["assets"]:
                name = Path(asset["path"]).name
                seen_terms[name] = asset
                if (asset.get("source_kind", "same_commit") != "same_commit"
                        or asset.get("source_byte_range") is not None
                        or name not in reviewed["terms"]
                        or asset.get("sha256") != reviewed["terms"][name]
                        or asset.get("source_sha256") != reviewed["terms"][name]
                        or asset.get("content_kind") != "full_license_text"):
                    raise RuntimeError("Reviewed parent original terms hash or classification differs")
            if set(seen_terms) != set(reviewed["terms"]):
                raise RuntimeError("Reviewed parent license package scope differs")
        exact_matches += 1

        kind = entry["content_kind"]
        options = entry["complete_license_options_present"]
        if kind not in {"full_license_text", "notice_only"} or type(options) is not list or any(not isinstance(value, str) or not value for value in options):
            raise RuntimeError("Invalid license text classification")
        if (kind == "full_license_text") != bool(options):
            raise RuntimeError("License notice cannot claim a complete license option")
        texts = []
        has_full_text = False
        for asset in entry["assets"]:
            raw = recorded(asset)
            asset_kind = asset.get("content_kind")
            if asset["path"] in all_assets or asset_kind not in {"full_license_text", "notice_only"}:
                raise RuntimeError("Duplicate or inconsistent upstream license asset")
            all_assets.add(asset["path"])
            source_kind = asset.get("source_kind", "same_commit")
            if source_kind == "same_commit":
                _same_commit_source(asset, raw, entry, repo, commit, published_sources)
            elif source_kind == "linked_authority":
                _linked_terms(asset, raw, entry, recorded, repo, commit, published_sources)
            else:
                raise RuntimeError("Unreviewed license source kind")
            has_full_text |= asset_kind == "full_license_text"
            texts.append({"source": str(source / asset["path"]),
                          "path": (destination / asset["path"]).relative_to(destination.parent.parent).as_posix(),
                          **identities[asset["path"]], "origin": "verified_upstream_overlay",
                          "source_url": asset["source_url"], "source_kind": source_kind,
                          "content_kind": asset_kind})
        if not texts:
            raise RuntimeError("License classification differs from complete source texts")
        supplements = entry.get("supplemental", [])
        if type(supplements) is not list or len(supplements) > 1:
            raise RuntimeError("Unreviewed historical supplement inventory")
        for asset in supplements:
            raw = recorded(asset)
            if asset["path"] in all_assets:
                raise RuntimeError("Duplicate historical license supplement")
            all_assets.add(asset["path"])
            _historical_terms(asset, raw, entry, recorded, repo, commit, published_sources)
            texts.append({"source": str(source / asset["path"]),
                          "path": (destination / asset["path"]).relative_to(destination.parent.parent).as_posix(),
                          **identities[asset["path"]], "origin": "verified_historical_license_text",
                          "source_url": asset["source_url"], "source_kind": "historical_notice",
                          "content_kind": "full_license_text", "provenance_verified": True,
                          "legal_review": "not_performed"})
            has_full_text = True
        if has_full_text != (kind == "full_license_text"):
            raise RuntimeError("License classification differs from complete source texts")
        package = available.get(key)
        if package is None:
            continue
        if any(package.get(field) != entry[field] for field in ["name", "version"]) or package.get("license") != entry["declared_license"] or _repo(package.get("repository")) != repo:
            raise RuntimeError("License overlay package metadata differs")
        directory = Path(package["manifest_path"]).parent
        for name in [".cargo_vcs_info.json", "Cargo.toml.orig"]:
            _check_identity(files.package(directory, name), pub_ev[name],
                            "Current package source differs from exact-commit evidence")
        matched[key] = {"texts": texts, "complete_text": kind == "full_license_text",
                        "content_kind": kind, "commit": commit,
                        "full_text_gap": entry["unresolved_full_text_reason"],
                        "historical_provenance": bool(supplements),
                        "manifest_provenance": "raw_exact_match"}

    entries = manifest["packages"]
    current_unresolved = [entry["id"] for entry in entries
                          if entry["content_kind"] != "full_license_text"
                          or entry["unresolved_full_text_reason"] is not None]
    if manifest.get("unresolved_full_license_text") != current_unresolved:
        raise RuntimeError("Current license unresolved summary differs from its packages")
    expected_summary = {
        "requested_packages": len(entries),
        "exact_commit_manifest_matches": exact_matches,
        "full_license_text_packages": sum(entry["content_kind"] == "full_license_text" for entry in entries),
        "notice_only_packages": sum(entry["content_kind"] == "notice_only" for entry in entries),
        "overlay_files": len(all_assets),
        "source_archives": len(source_archives),
        "historical_text_packages": sum(bool(entry.get("supplemental")) for entry in entries),
    }
    summary = manifest.get("summary")
    if (type(summary) is not dict
            or any(type(summary.get(key)) is not int or summary[key] != value
                   for key, value in expected_summary.items())):
        raise RuntimeError("Current license count summary differs from its packages")
    data["inventory.json"] = raw_inventory
    return {"packages": matched, "record": {
        "status": "verified", "manifest": {"path": (destination / "manifest.json").relative_to(destination.parent.parent).as_posix(), **identities["manifest.json"]},
        "matched_packages": len(matched),
        "complete_text_packages": sum(value["complete_text"] for value in matched.values()),
        "notice_only_packages": sum(not value["complete_text"] for value in matched.values()),
        "historical_text_packages": sum(value["historical_provenance"] for value in matched.values()),
        "exact_commit_manifest_matches": exact_matches,
        "legal_review": "not_performed",
        "source_archives": [{**row, "path": (destination / row["path"]).relative_to(destination.parent.parent).as_posix()} for row in source_archives],
        "archived_evidence_files": len(data),
        "scope": "Reviewed exact-version declarations and full terms, including explicitly identified historical originals; byte provenance and delivery checks only, no legal review"}}, data


def _distribution_upstream_names(source, data, files=DISK):
    """Subset of verified `licenses/upstream/` files shipped in end-user packages.

    Always verified first by `_verified_overlay`; ships only the verified license
    texts (`overlay/`), weak-copyleft MPL-2.0 covered-source archive, and the
    index (`README.md`, `manifest.json`).
    """
    manifest = _json(data["manifest.json"].decode("utf-8"))
    mpl_packages = {
        (entry["name"], entry["version"])
        for entry in manifest["packages"]
        if "MPL-2.0" in entry.get("declared_license", "")
    }
    mpl_archives = {
        row["path"]
        for row in manifest.get("source_archives", [])
        if (row.get("package"), row.get("version")) in mpl_packages
    }
    return [
        name
        for name in sorted(data, key=Path)
        if name in {"README.md", "manifest.json"}
        or name.startswith("overlay/")
        or name in mpl_archives
    ]


def upstream_files(root, files=DISK):
    """Return validated offline notices and copyleft source for CLI, wheel and npm payloads."""
    source = Path(root) / "licenses/upstream"
    if not files.exists(source):
        raise RuntimeError("Required upstream attribution directory is unavailable")
    result, data = _verified_overlay(source, Path("package/licenses/upstream"), [], files)
    if result["record"]["status"] != "verified":
        raise RuntimeError("Upstream attribution did not validate")
    return {"licenses/upstream/" + name: data[name]
            for name in _distribution_upstream_names(source, data, files)}
