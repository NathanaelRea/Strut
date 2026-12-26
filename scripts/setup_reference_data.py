#!/usr/bin/env python3
"""Fetch the reference data that tests and agents need, once per machine.

The committed manifest ``tests/fixtures/opensees/reference-data.lock.json``
pins every input by sha256 or git commit. Each one downloads once into
``<cache>/reference/`` and every checkout and worktree reuses it. ``<cache>``
is ``$STRUT_CACHE_DIR``, else ``$XDG_CACHE_HOME/strut``, else ``~/.cache/strut``.

What gets installed:

* ``files``: data files (ground motions and other non-Tcl inputs) that the
  committed example Tcl reads. Each one is pinned by its own sha256 and by the
  sha256 of its source file or archive. OpenSees wiki sources are fetched
  from a commit-pinned mirror first. Each file is copied into
  ``tests/fixtures/opensees/<path>``.
* ``trees``: archives or selected archive members extracted into
  ``tests/fixtures/opensees/<path>``. This includes pinned OpenSees examples
  and OpenSeesPy documentation scripts and input data.
* The mega-tall, centrifuge, and effective-stress slope models are generated from rules and
  compact tables under ``scripts/``.
* ``git``: source trees cloned at a pinned commit into the cache and linked
  from ``docs/agent-reference/<path>``. These are OpenSees (matching the locked
  binary) and Modular (the ``mojo/v1.2.0`` tag, matching the Mojo toolchain).
  An entry's ``links`` map
  adds extra ``docs/agent-reference/<name>`` links to files inside the tree.

Fixture data is copied, not linked, because the harness writes recorder
output next to the scripts it mirrors and must never write into the cache.

Subcommands:
  install (default)  Fetch anything missing and materialize it. Safe to re-run.
  check              Exit 1 and list what is missing or wrong in this checkout.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from setup_opensees import cache_root  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "opensees"
MANIFEST = FIXTURE_ROOT / "reference-data.lock.json"
AGENT_REFERENCE = REPO_ROOT / "docs" / "agent-reference"

USER_AGENT = "strut-reference-data/1.0"
REQUEST_INTERVAL_S = 1.0
TREE_MARKER = ".strut-tree-source"
GIT_MARKER = ".strut-git-commit"


def log(message: str) -> None:
    print(f"[setup_reference_data] {message}", file=sys.stderr, flush=True)


def die(message: str) -> None:
    print(f"[setup_reference_data] error: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def reference_cache() -> Path:
    return cache_root() / "reference"


def blob_path(sha256: str) -> Path:
    return reference_cache() / "blobs" / "sha256" / sha256


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> dict:
    if not MANIFEST.is_file():
        die(f"manifest not found: {MANIFEST}")
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if data.get("version") != 1:
        die(f"unsupported manifest version in {MANIFEST}")
    for key in ("sources", "files", "trees", "git"):
        data.setdefault(key, [] if key != "sources" else {})
    return data


def selected_trees(manifest: dict) -> list[dict]:
    include_source = os.getenv("STRUT_RUN_SOURCE_EXAMPLES", "1") == "1"
    return [
        entry
        for entry in manifest["trees"]
        if include_source or not entry.get("source_example_opt_in")
    ]


def safe_relative(raw: str) -> PurePosixPath:
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        die(f"unsafe path in manifest: {raw!r}")
    return path


def atomic_write(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        # mkstemp creates 0600; give installed files normal permissions.
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class Downloader:
    """Polite sequential downloads: one request per REQUEST_INTERVAL_S."""

    def __init__(self) -> None:
        self._last = 0.0
        self.count = 0

    def fetch(self, url: str) -> bytes:
        for delay in (1, 2, 4):
            try:
                return self._fetch_once(url)
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 502, 503, 504):
                    raise
                exc.close()
                log(f"HTTP {exc.code} fetching {url}, retrying in {delay}s")
                time.sleep(delay)
        return self._fetch_once(url)

    def _fetch_once(self, url: str) -> bytes:
        wait = REQUEST_INTERVAL_S - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        self.count += 1
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()


def ensure_blob(sha256: str, source: dict, downloader: Downloader) -> Path:
    path = blob_path(sha256)
    if path.is_file():
        return path
    errors = []
    for url in source["urls"]:
        log(f"downloading {url}")
        try:
            data = downloader.fetch(url)
        except OSError as exc:
            errors.append(f"{url}: {exc}")
            continue
        actual = sha256_bytes(data)
        if actual != sha256:
            errors.append(f"{url}: sha256 {actual}, expected {sha256}")
            continue
        atomic_write(path, data)
        return path
    die("could not fetch a verified copy:\n  " + "\n  ".join(errors))
    raise AssertionError("unreachable")


def read_member(archive: Path, kind: str, member: str) -> bytes:
    if kind == "zip":
        with zipfile.ZipFile(archive) as zf:
            return zf.read(member)
    for name, data in iter_archive(archive, kind):
        if name == member:
            return data
    die(f"member {member!r} not found in {archive}")
    raise AssertionError("unreachable")


def iter_archive(archive: Path, kind: str, select: Callable[[str], bool] | None = None):
    """Yield (member name, bytes) for selected files in the archive."""
    if kind == "zip":
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if not info.is_dir() and (select is None or select(info.filename)):
                    yield info.filename, zf.read(info)
        return
    if kind == "rar":
        try:
            import libarchive  # type: ignore[import-not-found]
        except ImportError:
            die("extracting RAR needs libarchive-c; run via `uv run` after `uv sync`")
        with libarchive.file_reader(str(archive)) as reader:
            for entry in reader:
                if not entry.isfile or (
                    select is not None and not select(entry.pathname)
                ):
                    continue
                yield entry.pathname, b"".join(entry.get_blocks())
        return
    die(f"unsupported archive kind: {kind}")


def file_status(entry: dict) -> str | None:
    target = FIXTURE_ROOT / safe_relative(entry["path"])
    if not target.is_file():
        return "missing"
    if sha256_file(target) != entry["sha256"]:
        return "sha256 mismatch"
    return None


def install_file(entry: dict, sources: dict, downloader: Downloader) -> bool:
    if file_status(entry) is None:
        return False
    source = sources[entry["source"]]
    blob = ensure_blob(entry["source"], source, downloader)
    member = entry.get("member")
    data = (
        blob.read_bytes()
        if member is None
        else read_member(blob, source["kind"], member)
    )
    if sha256_bytes(data) != entry["sha256"]:
        die(f"{entry['path']}: extracted sha256 does not match the manifest")
    atomic_write(FIXTURE_ROOT / safe_relative(entry["path"]), data)
    return True


def tree_target(entry: dict) -> Path:
    relative = safe_relative(entry["path"])
    target = FIXTURE_ROOT
    for part in relative.parts:
        target /= part
        if target.is_symlink():
            die(f"refusing to install a fixture tree through symlink {target}")
    return target


def tree_stamp(entry: dict) -> str:
    if "include" not in entry and "prefix" not in entry:
        return entry["source"]
    extraction = {
        key: value for key, value in entry.items() if key != "source_example_opt_in"
    }
    return sha256_bytes(json.dumps(extraction, sort_keys=True).encode("utf-8"))


def tree_status(entry: dict) -> str | None:
    target = tree_target(entry)
    marker = target / TREE_MARKER
    if marker.is_symlink() or not marker.is_file():
        return "missing"
    contents = marker.read_text(encoding="utf-8").strip()
    if "include" not in entry and "prefix" not in entry:
        return None if contents == entry["source"] else "stale"

    stamp, _, members = contents.partition("\n")
    if stamp != tree_stamp(entry):
        return "stale"
    installed = [PurePosixPath(name) for name in members.splitlines()]
    if not installed or any(
        not rel.parts
        or rel.is_absolute()
        or ".." in rel.parts
        or not (target / rel).is_file()
        for rel in installed
    ):
        return "missing files"
    return None


def install_tree(entry: dict, sources: dict, downloader: Downloader) -> bool:
    if tree_status(entry) is None:
        return False
    target = tree_target(entry)
    filtered = "include" in entry or "prefix" in entry
    if target.exists():
        if (REPO_ROOT / ".git").exists():
            tracked = subprocess.run(
                ["git", "--literal-pathspecs", "ls-files", "-z", "--", str(target)],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
            ).stdout
            if tracked:
                die(f"refusing to replace fixture tree with tracked files: {target}")
        if filtered:
            marker = target / TREE_MARKER
            if marker.is_symlink() or not marker.is_file():
                die(f"refusing to replace unmarked fixture tree: {target}")

    source = sources[entry["source"]]
    blob = ensure_blob(entry["source"], source, downloader)
    prefix = (
        safe_relative(entry["prefix"]).as_posix() + "/" if "prefix" in entry else ""
    )
    exclude = set(entry.get("exclude", []))
    patterns = [safe_relative(pattern) for pattern in entry.get("include", [])]
    matched = set()

    def select(raw: str) -> bool:
        name = raw.replace("\\", "/")
        if not name.startswith(prefix):
            return False
        relative_name = name[len(prefix) :]
        if (relative_name if prefix else raw) in exclude:
            return False
        if "include" not in entry:
            return True
        rel = safe_relative(relative_name)
        # PurePosixPath.match can match from the right. Require an archive-root-relative match.
        matches = {
            pattern
            for pattern in patterns
            if len(rel.parts) == len(pattern.parts) and rel.match(pattern)
        }
        matched.update(matches)
        return bool(matches)

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{target.name}."))
    try:
        installed = []
        for name, data in iter_archive(blob, source["kind"], select):
            rel = safe_relative(name.replace("\\", "/")[len(prefix) :])
            out = staging / rel
            if rel.as_posix() == TREE_MARKER or out.exists():
                die(f"{entry['path']}: conflicting archive member {name!r}")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            installed.append(rel.as_posix())
        missing = set(patterns) - matched
        if missing:
            die(
                f"{entry['path']}: no archive files match {', '.join(map(str, sorted(missing)))}"
            )
        stamp = [tree_stamp(entry)]
        if filtered:
            if not installed:
                die(f"{entry['path']}: archive selection is empty")
            stamp.extend(sorted(installed))
        (staging / TREE_MARKER).write_text("\n".join(stamp) + "\n", encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    log(f"extracted {len(installed)} files into {target.relative_to(REPO_ROOT)}")
    return True


def git_cache_dir(entry: dict) -> Path:
    return reference_cache() / "git" / f"{entry['name']}-{entry['commit'][:12]}"


def ensure_git(entry: dict) -> Path:
    dest = git_cache_dir(entry)
    marker = dest / GIT_MARKER
    if (
        marker.is_file()
        and marker.read_text(encoding="utf-8").strip() == entry["commit"]
    ):
        return dest
    if dest.exists():
        shutil.rmtree(dest)
    staging = dest.with_name(dest.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    ref = entry.get("ref")
    log(f"cloning {entry['url']} at {ref or entry['commit']} (shallow)")
    if ref is None:
        subprocess.run(["git", "init", "--quiet", str(staging)], check=True)
        subprocess.run(
            ["git", "fetch", "--quiet", "--depth", "1", entry["url"], entry["commit"]],
            cwd=staging,
            check=True,
        )
        subprocess.run(
            ["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"],
            cwd=staging,
            check=True,
        )
    else:
        subprocess.run(
            [
                "git",
                "-c",
                "advice.detachedHead=false",
                "clone",
                "--quiet",
                "--depth",
                "1",
                "--branch",
                ref,
                entry["url"],
                str(staging),
            ],
            check=True,
        )
    head = subprocess.run(
        ["git", "-C", str(staging), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != entry["commit"]:
        shutil.rmtree(staging, ignore_errors=True)
        die(
            f"{entry['url']} {ref or entry['commit']} is {head}, manifest pins {entry['commit']}"
        )
    # Read-only reference copy: drop history so agents cannot commit into it.
    shutil.rmtree(staging / ".git")
    (staging / GIT_MARKER).write_text(entry["commit"] + "\n", encoding="utf-8")
    staging.rename(dest)
    return dest


def link_agent_reference(rel: str, target: Path) -> None:
    link = AGENT_REFERENCE / safe_relative(rel)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if Path(os.readlink(link)) == target:
            return
        link.unlink()
    elif link.exists():
        log(
            f"leaving existing {link.relative_to(REPO_ROOT)} in place (not a link); "
            "delete it to use the shared copy"
        )
        return
    link.symlink_to(target, target_is_directory=target.is_dir())


def cmd_install(skip_agent_reference: bool) -> None:
    manifest = load_manifest()
    fixture_trees = selected_trees(manifest)
    sources = manifest["sources"]
    downloader = Downloader()
    reference_cache().mkdir(parents=True, exist_ok=True)
    with open(reference_cache() / ".install.lock", "w") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        written = sum(
            install_file(entry, sources, downloader) for entry in manifest["files"]
        )
        trees = sum(install_tree(entry, sources, downloader) for entry in fixture_trees)
        regenerated = sum(bundle.ensure_bundle() for bundle in generated_bundles())
        if not skip_agent_reference:
            for entry in manifest["git"]:
                tree = ensure_git(entry)
                link_agent_reference(entry["path"], tree)
                for name, inner in entry.get("links", {}).items():
                    target = tree / safe_relative(inner)
                    if not target.exists():
                        die(f"{entry['name']} has no {inner} to link as {name}")
                    link_agent_reference(name, target)
    log(
        f"fixtures: {len(manifest['files'])} files ({written} written), "
        f"{len(fixture_trees)} trees ({trees} extracted); "
        f"{regenerated} generated models refreshed; "
        f"{downloader.count} download(s); cache {reference_cache()}"
    )
    problems = collect_problems(
        manifest, include_agent_reference=not skip_agent_reference
    )
    if problems:
        die("install incomplete:\n  " + "\n  ".join(problems))


def megatall_bundle():
    """The mega-tall model generator (imported lazily; it lives under scripts/)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.megatall_recon import bundle

    return bundle


def generated_bundles():
    megatall = megatall_bundle()
    from scripts.centrifuge_recon import bundle as centrifuge

    from scripts.slope_recon import bundle as slope

    return megatall, centrifuge, slope


def collect_problems(manifest: dict, include_agent_reference: bool) -> list[str]:
    problems = []
    for entry in manifest["files"]:
        status = file_status(entry)
        if status:
            problems.append(f"tests/fixtures/opensees/{entry['path']}: {status}")
    for entry in selected_trees(manifest):
        status = tree_status(entry)
        if status:
            problems.append(f"tests/fixtures/opensees/{entry['path']}/: {status}")
    for bundle in generated_bundles():
        if not bundle.bundle_is_current():
            problems.append(
                f"{bundle.FIXTURE_DIR.relative_to(REPO_ROOT)}/: generated model missing or stale"
            )
    if include_agent_reference:
        for entry in manifest["git"]:
            for name in [entry["path"], *entry.get("links", {})]:
                if not (AGENT_REFERENCE / name).exists():
                    problems.append(f"docs/agent-reference/{name}: missing")
    return problems


def cmd_check(include_agent_reference: bool) -> None:
    problems = collect_problems(load_manifest(), include_agent_reference)
    if problems:
        print("reference data incomplete; run: uv run scripts/setup_reference_data.py")
        for problem in problems:
            print(f"  {problem}")
        raise SystemExit(1)
    print("reference data OK")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command")
    install = sub.add_parser(
        "install", help="fetch and materialize everything (default)"
    )
    install.add_argument(
        "--fixtures-only",
        action="store_true",
        help="skip docs/agent-reference (pinned source clones)",
    )
    check = sub.add_parser("check", help="report missing or mismatched data")
    check.add_argument("--fixtures-only", action="store_true")
    args = parser.parse_args()

    if args.command in (None, "install"):
        cmd_install(skip_agent_reference=getattr(args, "fixtures_only", False))
    elif args.command == "check":
        cmd_check(include_agent_reference=not args.fixtures_only)


if __name__ == "__main__":
    main()
