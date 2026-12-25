"""Keep the check workflow's Cargo cache to what is slow to build and safe to reuse.

The cache holds `target/` and Cargo's downloads. Third-party crates are keyed by
Cargo.lock, so Cargo reuses them as they are. The Rust vendored crates under
`vendor/` (directories with their own `Cargo.toml`, excluding `vendor/web/`) are
path dependencies: after a checkout their files are newer than any cached
artifact and Cargo would rebuild them all. `restore` gives them an old
modification time, but only when the cache was saved from the same Rust vendor
tree (`vendor-key`), so a changed vendored crate always rebuilds. The
workspace's own crates always rebuild.

    python scripts/ci_cache.py key           # the dependencies' part of the cache key
    python scripts/ci_cache.py vendor-key    # the Rust vendored crates' part of the cache key
    python scripts/ci_cache.py cli-bin-key   # source hash for the cached debug markitai CLI
    python scripts/ci_cache.py restore       # after the cache restore, before cargo
    python scripts/ci_cache.py prune         # before the cache save
    python scripts/ci_cache.py prune-remote  # delete superseded Actions caches on a ref

`prune` removes the workspace crates' artifacts and executables (rebuilt by every
run), and, when the vendored crates were rebuilt here, their artifacts from the
cache's older tree, then records this tree. It never deletes a source file.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse

STATE = ".ci-cache.json"
# The time vendored sources are given; any cached artifact is newer.
OLD = 946684800  # 2000-01-01
# The artifact directories Cargo reuses; everything else in a profile is per-run output.
KEPT = ("deps", "build", ".fingerprint")
# Files that affect `cargo build --locked -p markitai-cli` (used by website-check.yml's binary cache).
CLI_BIN_CRATES = ("crates/markitai-core/", "crates/markitai-cli/", "crates/markitai-vision/")
CLI_BIN_EXACT = frozenset(("Cargo.toml", "Cargo.lock", "crates/markitai-core/tests/fixtures/config_defaults.json"))
CLI_BIN_PREFIXES = (".cargo/", "vendor/web/", "licenses/pricing/", "docs/schema/")
_CRATE_TESTS_RE = re.compile(r"^crates/[^/]+/tests/")
_WEB_ROOT = "crates/markitai-cli/src/server/web/"
_WEB_DIST = "crates/markitai-cli/src/server/web/dist/"
# Managed cache lanes pruned by `prune-remote`, grouped up to `-rust<toolchain>-`.
_MANAGED_LANE_RE = re.compile(r"^((?:check-v1|desktop-web-cargo-v1|website-cli-v1)-.+?)-rust")


def dependency_key(root):
    """A hash of what the cached artifacts depend on: the third-party packages Cargo.lock pins and the
    manifests, leaving out `version = ` lines, so a release commit (which bumps the workspace version)
    keeps the key."""
    digest = hashlib.sha256()
    for package in (root / "Cargo.lock").read_text(encoding="utf-8").split("[[package]]"):
        if "\nsource = " in package:
            digest.update(package.encode())
    manifests = [root / "Cargo.toml", *sorted((root / "crates").glob("*/Cargo.toml")),
                 *sorted((root / ".cargo").glob("config*"))]
    for manifest in manifests:
        text = manifest.read_text(encoding="utf-8")
        digest.update(manifest.relative_to(root).as_posix().encode() + b"\0")
        digest.update(re.sub(r"(?m)^version = .*$", "", text).encode())
    return digest.hexdigest()[:32]


def git(root, *arguments):
    return subprocess.run(
        ["git", *arguments], cwd=root, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout


def rust_vendor_dirs(root):
    """Sorted relative POSIX paths (`vendor/<crate>`) of Rust vendored crates in HEAD.

    Excludes `vendor/web/` (frontend JS/font assets that have no Cargo.toml) so web asset
    updates never invalidate Rust Cargo caches.
    """
    dirs = set()
    for line in git(root, "ls-tree", "-r", "--name-only", "HEAD", "vendor").splitlines():
        parts = line.split("/")
        if len(parts) == 3 and parts[0] == "vendor" and parts[2] == "Cargo.toml":
            dirs.add(f"vendor/{parts[1]}")
    return sorted(dirs)


def vendor_tree(root):
    """Hash of HEAD's Rust vendored crate trees only (excludes `vendor/web/`)."""
    dirs = rust_vendor_dirs(root)
    if not dirs:
        return hashlib.sha256(b"").hexdigest()[:32]
    listing = git(root, "ls-tree", "-d", "HEAD", "--", *dirs)
    return hashlib.sha256(listing.encode("utf-8")).hexdigest()[:32]


def is_cli_binary_source(path, rust_vendors):
    """Whether tracked `path` can affect `cargo build --locked -p markitai-cli`."""
    if path in CLI_BIN_EXACT or path.startswith(CLI_BIN_PREFIXES):
        return True
    if any(path.startswith(vendor + "/") for vendor in rust_vendors):
        return True
    if path.startswith(CLI_BIN_CRATES):
        if _CRATE_TESTS_RE.match(path):
            return False
        if path.startswith(_WEB_ROOT) and not path.startswith(_WEB_DIST):
            return False
        return True
    return False


def cli_binary_key(root):
    """Hash of HEAD's sources that build `target/debug/markitai`."""
    rust_vendors = rust_vendor_dirs(root)
    listing = subprocess.run(
        ["git", "ls-tree", "-r", "-z", "HEAD"], cwd=root, capture_output=True, check=True
    ).stdout
    entries = sorted(
        entry for entry in listing.split(b"\0")
        if entry and is_cli_binary_source(entry.split(b"\t", 1)[1].decode("utf-8", "surrogateescape"), rust_vendors)
    )
    return hashlib.sha256(b"\n".join(entries)).hexdigest()[:32]


def select_stale_caches(caches, *, ref="refs/heads/main", keep=2):
    """Return superseded managed caches on `ref`, keeping the newest `keep` per lane."""
    lanes = {}
    for cache in caches:
        if cache.get("ref") != ref:
            continue
        match = _MANAGED_LANE_RE.match(cache.get("key", ""))
        if not match:
            continue
        lanes.setdefault(match.group(1), []).append(cache)
    stale = []
    for entries in lanes.values():
        ordered = sorted(entries, key=lambda item: (item.get("created_at", ""), item.get("id", 0)), reverse=True)
        stale.extend(ordered[max(0, keep):])
    return sorted(stale, key=lambda item: (item.get("key", ""), item.get("id", 0)))


def prune_remote(repo, ref="refs/heads/main", keep=2):
    """Delete superseded GitHub Actions caches for managed lanes on `ref` via `gh api`."""
    query = urllib.parse.urlencode({"per_page": 100, "ref": ref})
    listing = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", f"repos/{repo}/actions/caches?{query}"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if listing.returncode != 0:
        sys.stderr.write(listing.stderr)
        raise SystemExit(f"ci_cache: failed to list Actions caches (exit {listing.returncode})")
    pages = json.loads(listing.stdout or "[]")
    caches = [cache for page in pages for cache in page.get("actions_caches", [])]
    stale = select_stale_caches(caches, ref=ref, keep=keep)
    deleted = 0
    for cache in stale:
        cache_id = cache["id"]
        result = subprocess.run(
            ["gh", "api", "-X", "DELETE", f"repos/{repo}/actions/caches/{cache_id}"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode == 0:
            deleted += 1
        elif "404" not in result.stderr:
            sys.stderr.write(f"ci_cache: could not delete cache {cache_id} ({cache.get('key')}): {result.stderr}\n")
    print(f"ci_cache: pruned {deleted} of {len(stale)} superseded caches on {ref} (keeping latest {keep} per lane)")
    return 0


def cargo_metadata(root, *arguments):
    """`cargo metadata --no-deps`: no dependency is resolved, so it needs no crate this host's build left out
    (resolving every platform's dependencies offline fails on any runner)."""
    command = ["cargo", "metadata", "--no-deps", "--format-version", "1", "--offline", *arguments]
    run = subprocess.run(
        command, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if run.returncode != 0:
        try:
            sys.stderr.write(run.stderr)
        except UnicodeEncodeError:
            sys.stderr.buffer.write(run.stderr.encode("utf-8", "replace"))
        raise SystemExit(f"ci_cache: {' '.join(command)} exited with {run.returncode}")
    return json.loads(run.stdout)


def crate_names(root):
    """`(workspace, vendored)`: the names a crate's artifacts start with ('-' as '_'), from `cargo metadata`.
    The vendored crates are outside the workspace, so each manifest is read on its own."""
    workspace, vendored = set(), set()
    for package in cargo_metadata(root, "--locked")["packages"]:
        names = [package["name"], *(target["name"] for target in package["targets"])]
        workspace |= {name.replace("-", "_") for name in names}
    for manifest in sorted((root / "vendor").glob("*/Cargo.toml")):
        for package in cargo_metadata(root, "--manifest-path", str(manifest))["packages"]:
            # A dependency builds only its library and build script, named after it.
            names = [package["name"], *(target["name"] for target in package["targets"]
                                        if not {"bin", "example", "test", "bench"} & set(target["kind"]))]
            vendored |= {name.replace("-", "_") for name in names}
    return workspace, vendored


def crate_of(entry):
    """`libfoo_bar-0123abcd.rlib`, `foo-bar-0123abcd` or `foo_bar-0123abcd.d` -> `foo_bar`."""
    stem = entry.rsplit("-", 1)[0] if "-" in entry else entry.split(".", 1)[0]
    return stem.removeprefix("lib").replace("-", "_")


def profiles(target):
    """The profile directories under `target` (`debug`, `<triple>/debug`, ...)."""
    found = []
    for directory in [target, *(path for path in target.iterdir() if path.is_dir())] if target.is_dir() else []:
        found += [path for path in directory.iterdir() if path.is_dir() and (path / ".fingerprint").is_dir()]
    return found


def remove(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def restore(root, target):
    state_file = target / STATE
    if not state_file.is_file():
        print("ci_cache: no cached build; everything builds")
        state = {}
    else:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    current = vendor_tree(root)
    reused = state.get("vendor") == current
    if reused:
        dirs = rust_vendor_dirs(root)
        directories = set()
        if dirs:
            for name in git(root, "ls-files", "-z", "--", *dirs).split("\0"):
                if name and (root / name).is_file() and not (root / name).is_symlink():
                    path = root / name
                    os.utime(path, (OLD, OLD))
                    parent = path.parent
                    while parent != root and parent not in directories:
                        directories.add(parent)
                        parent = parent.parent
            # Age directories deepest-first so updating a child never bumps its parent's mtime;
            # build scripts watching directories (or without rerun-if-changed) stay cached.
            for directory in sorted(directories, key=lambda item: len(item.parts), reverse=True):
                os.utime(directory, (OLD, OLD))
        print(f"ci_cache: the cache was built from this Rust vendor tree ({current[:12]}); its vendored crates are reused")
    elif state:
        print(f"ci_cache: the cache was built from Rust vendor {state.get('vendor', '?')[:12]}, this is {current[:12]}; "
              "the vendored crates rebuild")
    if state:
        state_file.write_text(json.dumps({**state, "restored": time.time(), "vendor_reused": reused}),
                              encoding="utf-8")
    return 0


def prune(root, target):
    state_file = target / STATE
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    workspace, vendored = crate_names(root)
    # Vendored artifacts older than this run belong to the cache's other vendor/ tree.
    stale_before = state["restored"] if state.get("restored") and not state.get("vendor_reused") else None
    removed = 0
    for entry in target.iterdir() if target.is_dir() else []:
        if entry.name != STATE and entry.name != "CACHEDIR.TAG" and not profiles(entry) \
                and not (entry / ".fingerprint").is_dir():
            remove(entry)
    for profile in profiles(target):
        for entry in profile.iterdir():
            if entry.name not in KEPT:
                remove(entry)
        for kept in KEPT:
            for entry in (profile / kept).iterdir() if (profile / kept).is_dir() else []:
                crate = crate_of(entry.name)
                if crate in workspace or (stale_before and crate in vendored
                                          and entry.stat().st_mtime < stale_before):
                    remove(entry)
                    removed += 1
    state_file.write_text(json.dumps({"vendor": vendor_tree(root)}), encoding="utf-8")
    print(f"ci_cache: removed {removed} workspace{' and stale vendored' if stale_before else ''} artifacts")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["key", "vendor-key", "cli-bin-key", "restore", "prune", "prune-remote"])
    parser.add_argument("--target", help="the Cargo target directory (default: target)")
    parser.add_argument("--repo", help="GitHub repository (owner/name) for prune-remote")
    parser.add_argument("--ref", default="refs/heads/main", help="Git ref for prune-remote (default: refs/heads/main)")
    parser.add_argument("--keep", type=int, default=2, help="Newest caches to keep per lane for prune-remote")
    options = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    target = Path(options.target) if options.target else root / "target"
    if options.command == "key":
        print(dependency_key(root))
        return 0
    if options.command == "vendor-key":
        print(vendor_tree(root))
        return 0
    if options.command == "cli-bin-key":
        print(cli_binary_key(root))
        return 0
    if options.command == "prune-remote":
        repo = options.repo or os.environ.get("GITHUB_REPOSITORY")
        if not repo:
            parser.error("prune-remote needs --repo or GITHUB_REPOSITORY")
        return prune_remote(repo, ref=options.ref, keep=options.keep)
    return (restore if options.command == "restore" else prune)(root, target)


if __name__ == "__main__":
    sys.exit(main())
