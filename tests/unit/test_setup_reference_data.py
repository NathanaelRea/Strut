from __future__ import annotations

import importlib.util
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "setup_reference_data.py"


# Fixture directories built locally by a generator instead of downloaded.
GENERATED_FIXTURE_DIRS = (
    "OpenSeesExamples/MegaTallBuildingBenchmark",
    "OpenSeesManual/Centrifuge",
)

GENERATED_FIXTURE_FILES = (
    "OpenSeesExamplesPractical/dynamic_2d_effective_stress_analysis_of_slope/SlopeAnalysis2Deff.tcl",
)


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "strut_setup_reference_data_test_module", SCRIPT_PATH
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


setup_reference_data = _load_module()


def _manifest() -> dict:
    return setup_reference_data.load_manifest()


def test_manifest_entries_are_pinned_and_sourced():
    manifest = _manifest()
    sources = manifest["sources"]
    for sha, source in sources.items():
        assert len(sha) == 64
        assert source["kind"] in {"file", "zip", "rar"}
        assert source["urls"]
    used = set()
    for entry in manifest["files"]:
        assert len(entry["sha256"]) == 64
        assert entry["source"] in sources
        if sources[entry["source"]]["kind"] == "file":
            assert entry["member"] is None
        else:
            assert entry["member"]
        used.add(entry["source"])
    for entry in manifest["trees"]:
        assert entry["source"] in sources
        used.add(entry["source"])
    assert used == set(sources)
    for entry in manifest["git"]:
        assert len(entry["commit"]) == 40


def test_fixture_gitignore_matches_manifest():
    manifest = _manifest()
    gitignore = setup_reference_data.FIXTURE_ROOT / ".gitignore"
    lines = {
        line
        for line in gitignore.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    }
    expected = {f"/{entry['path']}" for entry in manifest["files"]}
    expected |= {f"/{entry['path']}/" for entry in manifest["trees"]}
    expected |= {f"/{path}/" for path in GENERATED_FIXTURE_DIRS}
    expected |= {f"/{path}" for path in GENERATED_FIXTURE_FILES}
    assert lines == expected


def test_every_direct_tcl_entry_is_committed_or_pinned():
    manifest = _manifest()
    pinned_files = {entry["path"] for entry in manifest["files"]}
    pinned_trees = [entry["path"] + "/" for entry in manifest["trees"]]
    fixture_root = setup_reference_data.FIXTURE_ROOT
    all_fixtures_root = (REPO_ROOT / "tests" / "fixtures").resolve()
    for manifest_path in sorted(
        (REPO_ROOT / "tests" / "validation").glob("*/direct_tcl_case.json")
    ):
        entry_tcl = json.loads(manifest_path.read_text(encoding="utf-8"))["entry_tcl"]
        entry = (REPO_ROOT / entry_tcl).resolve()
        try:
            rel = entry.relative_to(fixture_root).as_posix()
        except ValueError:
            entry.relative_to(all_fixtures_root)
            assert entry.is_file(), f"{manifest_path}: {entry_tcl} is not committed"
            continue
        if (
            any(rel.startswith(prefix) for prefix in pinned_trees)
            or rel in pinned_files
        ):
            continue
        assert entry.is_file(), f"{manifest_path}: {entry_tcl} is not committed"


def test_install_file_extracts_and_verifies_zip_member(tmp_path, monkeypatch):
    monkeypatch.setenv("STRUT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(setup_reference_data, "FIXTURE_ROOT", tmp_path / "fixtures")
    member_data = b"0.1 0.2 0.3\n"
    archive = tmp_path / "gm.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("GM.AT2", member_data)
    archive_bytes = archive.read_bytes()
    archive_sha = setup_reference_data.sha256_bytes(archive_bytes)
    sources = {archive_sha: {"kind": "zip", "urls": ["https://example.invalid/gm.zip"]}}
    entry = {
        "path": "Examples/GMfiles/gm.at2",
        "sha256": setup_reference_data.sha256_bytes(member_data),
        "source": archive_sha,
        "member": "GM.AT2",
    }

    class FakeDownloader:
        count = 0

        def fetch(self, url: str) -> bytes:
            self.count += 1
            return archive_bytes

    downloader = FakeDownloader()
    assert setup_reference_data.install_file(entry, sources, downloader) is True
    target = tmp_path / "fixtures" / "Examples" / "GMfiles" / "gm.at2"
    assert target.read_bytes() == member_data
    assert target.stat().st_mode & 0o777 == 0o644
    # Second run is a no-op: nothing written, nothing downloaded.
    assert setup_reference_data.install_file(entry, sources, downloader) is False
    assert downloader.count == 1


def test_install_file_rejects_tampered_download(tmp_path, monkeypatch):
    monkeypatch.setenv("STRUT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(setup_reference_data, "FIXTURE_ROOT", tmp_path / "fixtures")
    expected = b"real data\n"
    sha = setup_reference_data.sha256_bytes(expected)
    sources = {sha: {"kind": "file", "urls": ["https://example.invalid/gm.acc"]}}
    entry = {"path": "gm.acc", "sha256": sha, "source": sha, "member": None}

    class TamperedDownloader:
        count = 0

        def fetch(self, url: str) -> bytes:
            return b"tampered\n"

    with pytest.raises(SystemExit):
        setup_reference_data.install_file(entry, sources, TamperedDownloader())
    assert not (tmp_path / "fixtures" / "gm.acc").exists()
    assert not setup_reference_data.blob_path(sha).exists()


@pytest.fixture
def filtered_tree(tmp_path, monkeypatch):
    fixture_root = tmp_path / "fixtures"
    monkeypatch.setattr(setup_reference_data, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(setup_reference_data, "FIXTURE_ROOT", fixture_root)
    monkeypatch.setenv("STRUT_CACHE_DIR", str(tmp_path / "cache"))
    archive = tmp_path / "examples.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name in (
            "revision/SRC/wrong.tcl",
            "revision/EXAMPLES/Example/run.tcl",
            "revision/EXAMPLES/Example/unused.tcl",
            "revision/EXAMPLES/Example/results.out",
            "revision/EXAMPLES/Example/results.vtu",
            "revision/EXAMPLES/Example/results/visualization.tcl",
            "revision/EXAMPLES/Example/GM/motion.AT2",
        ):
            zf.writestr(name, name.encode())
    archive_bytes = archive.read_bytes()
    sha = setup_reference_data.sha256_bytes(archive_bytes)
    sources = {sha: {"kind": "zip", "urls": ["https://example.invalid/examples.zip"]}}
    entry = {
        "path": "upstream/EXAMPLES",
        "source": sha,
        "prefix": "revision/EXAMPLES",
        "include": ["Example/*.tcl", "Example/GM/*.AT2"],
        "exclude": ["Example/unused.tcl"],
    }

    class FakeDownloader:
        count = 0

        def fetch(self, url: str) -> bytes:
            self.count += 1
            return archive_bytes

    return entry, sources, FakeDownloader(), fixture_root / entry["path"]


def test_install_tree_selects_inputs_and_repairs_missing_members(filtered_tree):
    entry, sources, downloader, target = filtered_tree
    assert setup_reference_data.install_tree(entry, sources, downloader)
    members = {"Example/run.tcl", "Example/GM/motion.AT2"}
    assert {
        p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()
    } == (members | {setup_reference_data.TREE_MARKER})
    assert setup_reference_data.tree_status(entry) is None
    assert not setup_reference_data.install_tree(entry, sources, downloader)

    removed = target / "Example/GM/motion.AT2"
    removed.unlink()
    assert setup_reference_data.tree_status(entry) == "missing files"
    assert setup_reference_data.install_tree(entry, sources, downloader)
    assert removed.read_text() == "revision/EXAMPLES/Example/GM/motion.AT2"
    assert downloader.count == 1


def test_install_tree_rejects_unmatched_pattern_and_preserves_install(
    filtered_tree, capsys
):
    entry, sources, downloader, target = filtered_tree
    assert setup_reference_data.install_tree(entry, sources, downloader)
    changed = {**entry, "include": [*entry["include"], "Example/missing/*.tcl"]}
    assert setup_reference_data.tree_status(changed) == "stale"
    with pytest.raises(SystemExit):
        setup_reference_data.install_tree(changed, sources, downloader)
    assert "no archive files match Example/missing/*.tcl" in capsys.readouterr().err
    assert setup_reference_data.tree_status(entry) is None
    assert (target / "Example/run.tcl").is_file()


def test_install_tree_refuses_to_replace_tracked_files(filtered_tree, tmp_path, capsys):
    entry, sources, downloader, target = filtered_tree
    assert setup_reference_data.install_tree(entry, sources, downloader)
    tracked = target / "local.tcl"
    tracked.write_text("keep me")
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    subprocess.run(["git", "add", str(tracked)], cwd=tmp_path, check=True)
    changed = {**entry, "exclude": []}
    with pytest.raises(SystemExit):
        setup_reference_data.install_tree(changed, sources, downloader)
    assert (
        "refusing to replace fixture tree with tracked files" in capsys.readouterr().err
    )
    assert tracked.read_text() == "keep me"


def test_install_tree_refuses_symlinked_parent(filtered_tree, tmp_path, capsys):
    entry, sources, downloader, target = filtered_tree
    outside = tmp_path / "outside"
    outside.mkdir()
    target.parent.parent.mkdir()
    target.parent.symlink_to(outside, target_is_directory=True)
    with pytest.raises(SystemExit):
        setup_reference_data.install_tree(entry, sources, downloader)
    assert (
        "refusing to install a fixture tree through symlink" in capsys.readouterr().err
    )
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize(("code", "attempts"), [(503, 4), (403, 1)])
def test_reference_retry_limit(monkeypatch, code, attempts):
    from urllib.error import HTTPError

    downloader = setup_reference_data.Downloader()
    calls = []

    def reject(url):
        calls.append(url)
        raise HTTPError(url, code, "unavailable", {}, None)

    monkeypatch.setattr(downloader, "_fetch_once", reject)
    monkeypatch.setattr(setup_reference_data.time, "sleep", lambda _: None)
    with pytest.raises(HTTPError):
        downloader.fetch("https://example.org/fixture")
    assert len(calls) == attempts
