"""The workbench's installed Bun packages, compared with its lockfile."""
import json
import platform
import re
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "crates/markitai-cli/src/server/web"

_TRAILING_COMMA = re.compile(r'("(?:\\.|[^"\\])*")|,(\s*[}\]])')


def read_bun_lock(web=WEB):
    """Parse `bun.lock` (JSONC with trailing commas) into a dict."""
    text = (Path(web) / "bun.lock").read_text(encoding="utf-8")
    cleaned = _TRAILING_COMMA.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), text)
    return json.loads(cleaned)


def _node_modules_path(key):
    """Convert a bun.lock package key (`@scope/a`, `a/b`) to a `node_modules/...` path."""
    parts = key.split("/")
    segments = []
    index = 0
    while index < len(parts):
        if parts[index].startswith("@") and index + 1 < len(parts):
            segments.append(f"{parts[index]}/{parts[index + 1]}")
            index += 2
        else:
            segments.append(parts[index])
            index += 1
    return Path(*[part for seg in segments for part in ("node_modules", seg)]), segments[-1]


def _parse_spec(spec):
    """Split `name@version` (preserving leading `@scope/`), or return `(spec, None)`."""
    at = spec.rfind("@")
    if at <= 0:
        return spec, None
    return spec[:at], spec[at + 1:]


def locked_package(name, web=WEB):
    """Return `version`, `integrity`, and `resolved` URL for a top-level package in `bun.lock`."""
    entry = read_bun_lock(web)["packages"][name]
    pkg_name, version = _parse_spec(entry[0])
    resolved = entry[1] if len(entry) > 1 and entry[1] else (
        f"https://registry.npmjs.org/{pkg_name}/-/{pkg_name.rsplit('/', 1)[-1]}-{version}.tgz"
    )
    integrity = entry[3] if len(entry) > 3 else None
    return {"name": pkg_name, "version": version, "resolved": resolved, "integrity": integrity}


def _current_platform():
    """Return `(npm_os, npm_cpu)` for the running host."""
    if sys.platform == "darwin":
        npm_os = "darwin"
    elif sys.platform.startswith("linux"):
        npm_os = "linux"
    elif sys.platform in ("win32", "cygwin", "msys"):
        npm_os = "win32"
    else:
        npm_os = sys.platform
    arch = platform.machine().lower()
    cpu_map = {
        "arm64": "arm64",
        "aarch64": "arm64",
        "x86_64": "x64",
        "amd64": "x64",
        "x86": "ia32",
        "i386": "ia32",
        "i686": "ia32",
    }
    return npm_os, cpu_map.get(arch, arch)


def _matches_constraint(value, current):
    """Evaluate npm `os`/`cpu` metadata (single string or list, with optional `!` negation)."""
    if not value:
        return True
    items = [value] if isinstance(value, str) else list(value)
    negated = [item[1:] for item in items if isinstance(item, str) and item.startswith("!")]
    allowed = [item for item in items if isinstance(item, str) and not item.startswith("!")]
    if current in negated:
        return False
    return not allowed or current in allowed


def stale_web_dependencies(web=WEB):
    """What `node_modules` lacks or holds at another version than bun.lock.

    Platform-scoped optional packages for *other* OS/CPU targets may be absent,
    but a native platform package matching the current host (such as the
    current platform's `@typescript/native-preview-*` / `@typescript/typescript-*`)
    is required so `check.py` repairs missing compiler binaries automatically.
    """
    web = Path(web)
    lock = read_bun_lock(web)
    current_os, current_cpu = _current_platform()
    optional_names = set()
    for workspace in lock.get("workspaces", {}).values():
        optional_names.update(workspace.get("optionalDependencies", ()))
    for entry in lock.get("packages", {}).values():
        if isinstance(entry, list) and len(entry) >= 3 and isinstance(entry[2], dict):
            optional_names.update(entry[2].get("optionalDependencies", ()))

    problems = []
    for key, entry in lock.get("packages", {}).items():
        if not key or not isinstance(entry, list) or not entry:
            continue
        _, version = _parse_spec(entry[0])
        if not version or version.startswith(("workspace:", "link:", "file:")):
            continue
        meta = entry[2] if len(entry) >= 3 and isinstance(entry[2], dict) else {}
        rel_path, name = _node_modules_path(key)
        has_platform_meta = bool(meta.get("os") or meta.get("cpu"))
        if has_platform_meta:
            platform_match = (
                _matches_constraint(meta.get("os"), current_os)
                and _matches_constraint(meta.get("cpu"), current_cpu)
            )
            # Only treat as safely absent if it targets a different OS/CPU
            # (or specifies a libc variant we cannot trivially disambiguate).
            may_be_absent = not platform_match or bool(meta.get("libc"))
        else:
            may_be_absent = bool(meta.get("libc")) or name in optional_names
        try:
            installed = json.loads((web / rel_path / "package.json").read_text(encoding="utf-8")).get("version")
        except FileNotFoundError:
            if not may_be_absent:
                problems.append(f"{name} is not installed")
            continue
        except (OSError, ValueError):
            installed = None
        if installed != version:
            problems.append(f"{name} {installed or '(unreadable)'} is installed, the lockfile has {version}")
    return problems
