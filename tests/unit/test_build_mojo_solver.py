import os
import shutil
import sys
import threading
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_mojo_solver as build  # noqa: E402


def _write_sources(root: Path) -> Path:
    src = root / "src" / "mojo"
    (src / "sub").mkdir(parents=True)
    (src / "strut.mojo").write_text("fn main(): pass\n", encoding="utf-8")
    (src / "sub" / "util.mojo").write_text("fn helper(): pass\n", encoding="utf-8")
    return src


def _fingerprint(src: Path, **overrides) -> str:
    kwargs = {
        "compiler_version": "mojo=1.2.0",
        "scripts_digest": "scripts-a",
        **overrides,
    }
    return build.build_fingerprint(src, "strut", ["--num-threads", "2"], **kwargs)


def test_fingerprint_is_the_same_for_identical_source_in_two_worktrees(tmp_path):
    first = _write_sources(tmp_path / "worktree-a")
    second = _write_sources(tmp_path / "worktree-b")

    assert _fingerprint(first) == _fingerprint(second)


def test_fingerprint_changes_with_source_compiler_and_build_scripts(tmp_path):
    src = _write_sources(tmp_path)
    base = _fingerprint(src)

    assert _fingerprint(src, compiler_version="mojo=1.3.0") != base
    assert _fingerprint(src, scripts_digest="scripts-b") != base
    (src / "sub" / "util.mojo").write_text("fn helper(): return\n", encoding="utf-8")
    assert _fingerprint(src) != base


def test_fingerprint_includes_test_sources(tmp_path):
    src = _write_sources(tmp_path)
    tests = tmp_path / "tests" / "mojo"
    tests.mkdir(parents=True)
    (tests / "ci_solver.mojo").write_text("fn main(): pass\n", encoding="utf-8")
    base = _fingerprint(src, test_root=tests)

    assert base != _fingerprint(src)
    (tests / "ci_solver.mojo").write_text("fn main(): return\n", encoding="utf-8")
    assert _fingerprint(src, test_root=tests) != base


def test_build_scripts_digest_tracks_both_build_scripts(tmp_path):
    for name in ("build_mojo_solver.py", "mojo_target.py"):
        (tmp_path / name).write_text("a\n", encoding="utf-8")
    base = build.build_scripts_digest(tmp_path)

    (tmp_path / "mojo_target.py").write_text("b\n", encoding="utf-8")
    assert build.build_scripts_digest(tmp_path) != base


def test_build_threads_defaults_to_two(monkeypatch):
    monkeypatch.delenv("STRUT_MOJO_BUILD_THREADS", raising=False)
    assert build.build_threads() == 2
    monkeypatch.setenv("STRUT_MOJO_BUILD_THREADS", "6")
    assert build.build_threads() == 6


def test_cache_root_honors_env(monkeypatch, tmp_path):
    monkeypatch.setenv("STRUT_BUILD_CACHE", "0")
    assert build.build_cache_root() is None
    monkeypatch.setenv("STRUT_BUILD_CACHE", str(tmp_path))
    assert build.build_cache_root() == tmp_path
    monkeypatch.delenv("STRUT_BUILD_CACHE")
    assert build.build_cache_root() == Path.home() / ".cache" / "strut" / "builds"


def test_miss_then_publish_then_hit(tmp_path):
    cache = tmp_path / "cache"
    built = tmp_path / "worktree-a" / "strut"
    built.parent.mkdir()
    built.write_bytes(b"binary")
    target = tmp_path / "worktree-b" / "strut"
    target.parent.mkdir()

    assert not build.fetch_cached_build(cache, "fp", "strut", target)
    assert not target.exists()

    build.publish_build(cache, "fp", "strut", built)
    assert (cache / "fp" / "strut").read_bytes() == b"binary"
    assert not build.fetch_cached_build(cache, "other", "strut", target)

    assert build.fetch_cached_build(cache, "fp", "strut", target)
    assert target.read_bytes() == b"binary"
    assert os.access(target, os.X_OK)
    assert sorted(p.name for p in target.parent.iterdir()) == ["strut"]


def test_disabled_cache_never_hits_or_publishes(tmp_path):
    built = tmp_path / "strut"
    built.write_bytes(b"binary")

    build.publish_build(None, "fp", "strut", built)
    assert not build.fetch_cached_build(None, "fp", "strut", tmp_path / "copy")


def test_publish_is_atomic_and_leaves_no_temp_files(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    built = tmp_path / "strut"
    built.write_bytes(b"new")
    build.publish_build(cache, "fp", "strut", built)

    replaced = []
    real_replace = Path.replace

    def checking_replace(self, target):
        # Readers only ever see a complete file under the final name.
        assert self.parent == Path(target).parent
        assert self.read_bytes() == b"newer"
        assert Path(target).read_bytes() == b"new"
        replaced.append(Path(target))
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", checking_replace)
    built.write_bytes(b"newer")
    build.publish_build(cache, "fp", "strut", built)

    assert replaced == [cache / "fp" / "strut"]
    assert (cache / "fp" / "strut").read_bytes() == b"newer"
    assert [p.name for p in (cache / "fp").iterdir()] == ["strut"]


def test_failed_publish_removes_its_temp_file(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"
    built = tmp_path / "strut"
    built.write_bytes(b"binary")

    def failing_copy(src, dst):
        Path(dst).write_bytes(b"part")
        raise OSError("disk full")

    monkeypatch.setattr(build.shutil, "copy2", failing_copy)
    build.publish_build(cache, "fp", "strut", built)

    assert list((cache / "fp").iterdir()) == []
    assert "Could not publish" in capsys.readouterr().err


def test_compiler_version_change_misses_the_cache(tmp_path):
    src = _write_sources(tmp_path)
    cache = tmp_path / "cache"
    built = tmp_path / "strut"
    built.write_bytes(b"binary")
    build.publish_build(cache, _fingerprint(src), "strut", built)

    upgraded = _fingerprint(src, compiler_version="mojo=1.3.0")
    assert not build.fetch_cached_build(cache, upgraded, "strut", tmp_path / "out")


def test_prune_keeps_newest_entries(tmp_path):
    cache = tmp_path / "cache"
    for index in range(5):
        entry = cache / f"fp{index}"
        entry.mkdir(parents=True)
        (entry / "strut").write_bytes(b"x")
        os.utime(entry, (1000 + index, 1000 + index))

    build.prune_build_cache(cache, 3)

    assert sorted(p.name for p in cache.iterdir()) == ["fp2", "fp3", "fp4"]


def test_hit_marks_entry_as_recently_used(tmp_path):
    cache = tmp_path / "cache"
    for index in range(3):
        entry = cache / f"fp{index}"
        entry.mkdir(parents=True)
        (entry / "strut").write_bytes(b"x")
        os.utime(entry, (1000 + index, 1000 + index))

    assert build.fetch_cached_build(cache, "fp0", "strut", tmp_path / "strut")
    build.prune_build_cache(cache, 2)

    assert sorted(p.name for p in cache.iterdir()) == ["fp0", "fp2"]


def test_publish_prunes_with_the_configured_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("STRUT_BUILD_CACHE_MAX_ENTRIES", "2")
    cache = tmp_path / "cache"
    built = tmp_path / "strut"
    built.write_bytes(b"x")
    for index in range(3):
        build.publish_build(cache, f"fp{index}", "strut", built)
        os.utime(cache / f"fp{index}", (1000 + index, 1000 + index))
    build.publish_build(cache, "fp3", "strut", built)

    assert sorted(p.name for p in cache.iterdir()) == ["fp2", "fp3"]


@pytest.mark.parametrize("gpu", [False, True])
def test_fingerprint_args_have_no_worktree_paths(tmp_path, monkeypatch, gpu):
    """The real `_build_mojo` fingerprint must not see absolute worktree paths."""
    seen = {}

    def fake_fingerprint(src_root, out_name, target_args, *, test_root=None):
        seen["args"] = target_args
        raise SystemExit(0)

    monkeypatch.delenv("STRUT_MOJO_BUILD_THREADS", raising=False)
    monkeypatch.setattr(build, "build_fingerprint", fake_fingerprint)
    monkeypatch.setattr(build, "_max_installed", lambda: True)
    monkeypatch.setattr(build, "tcl_link_args", lambda: [])
    repo_root = tmp_path / "worktree"
    with pytest.raises(SystemExit):
        build._build_mojo(repo_root, gpu=gpu, with_tests=True)

    assert not any(str(repo_root) in arg for arg in seen["args"])
    assert seen["args"][seen["args"].index("--num-threads") + 1] == "2"


class _FakeCompiler:
    """Stands in for `uv run mojo build`, counting compiles."""

    def __init__(self, waiter_blocked, statuses):
        self.waiter_blocked = waiter_blocked
        self.statuses = list(statuses)
        self.lock = threading.Lock()
        self.calls = 0
        self.started = threading.Event()

    def __call__(self, cmd):
        with self.lock:
            self.calls += 1
            status = self.statuses.pop(0)
        if self.calls == 1:
            self.started.set()
            # Hold the build lock until the other worktree is blocked on it.
            assert self.waiter_blocked.wait(10)
        if status == 0:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"compiled")
        return status, ""


def _concurrent_cold_builds(tmp_path, monkeypatch, statuses):
    monkeypatch.setenv("STRUT_BUILD_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(build, "tcl_link_args", lambda: [])
    monkeypatch.setattr(
        build.subprocess,
        "run",
        lambda *a, **k: build.subprocess.CompletedProcess(a, 0),
    )
    waiter_blocked = threading.Event()
    real_announce = build._announce_wait

    def announce(fingerprint):
        real_announce(fingerprint)
        waiter_blocked.set()

    monkeypatch.setattr(build, "_announce_wait", announce)
    compiler = _FakeCompiler(waiter_blocked, statuses)
    monkeypatch.setattr(build, "_run_capture_output", compiler)

    roots = [tmp_path / "worktree-a", tmp_path / "worktree-b"]
    for root in roots:
        _write_sources(root)
    results = {}
    first = threading.Thread(
        target=lambda: results.update(a=build._build_mojo(roots[0], gpu=False))
    )
    first.start()
    assert compiler.started.wait(10)
    second = threading.Thread(
        target=lambda: results.update(b=build._build_mojo(roots[1], gpu=False))
    )
    second.start()
    first.join(20)
    second.join(20)
    return compiler, roots, results


def test_concurrent_cold_builds_compile_once(tmp_path, monkeypatch, capsys):
    compiler, roots, results = _concurrent_cold_builds(tmp_path, monkeypatch, [0])

    assert compiler.calls == 1
    assert results == {"a": 0, "b": 0}
    for root in roots:
        assert (root / "build" / "strut" / "strut").read_bytes() == b"compiled"
        assert (root / "build" / "strut" / "strut.src-sha256").is_file()
    out = capsys.readouterr().out
    assert "Waiting for another worktree's build of" in out
    assert "Build cache hit (shared)" in out


def test_failed_build_releases_the_lock_to_the_next_waiter(
    tmp_path, monkeypatch, capsys
):
    compiler, roots, results = _concurrent_cold_builds(tmp_path, monkeypatch, [1, 0])

    assert compiler.calls == 2
    assert results == {"a": 1, "b": 0}
    assert not (roots[0] / "build" / "strut" / "strut").exists()
    assert (roots[1] / "build" / "strut" / "strut").read_bytes() == b"compiled"


def test_prune_removes_only_stale_unheld_orphan_locks(tmp_path):
    cache = tmp_path / "cache"
    (cache / "live").mkdir(parents=True)
    for name in ("live", "orphan", "fresh"):
        (cache / f"{name}.lock").touch()
    for name in ("live", "orphan"):
        os.utime(cache / f"{name}.lock", (1000, 1000))

    build.prune_build_cache(cache, 20)

    assert sorted(p.name for p in cache.glob("*.lock")) == ["fresh.lock", "live.lock"]


def test_local_stamp_hit_seeds_the_shared_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("STRUT_BUILD_CACHE", str(cache))
    monkeypatch.setattr(build, "tcl_link_args", lambda: [])
    monkeypatch.setattr(
        build.subprocess,
        "run",
        lambda *a, **k: build.subprocess.CompletedProcess(a, 0),
    )
    compiles = []

    def compiler(cmd):
        compiles.append(cmd)
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"compiled")
        return 0, ""

    monkeypatch.setattr(build, "_run_capture_output", compiler)
    root = tmp_path / "worktree"
    _write_sources(root)
    assert build._build_mojo(root, gpu=False) == 0
    # A worktree built before the shared cache existed.
    shutil.rmtree(cache)

    assert build._build_mojo(root, gpu=False) == 0

    assert len(compiles) == 1
    assert [p.read_bytes() for p in cache.glob("*/strut")] == [b"compiled"]


def test_calibration_defaults_invalidate_solver_cache(tmp_path):
    src = _write_sources(tmp_path)
    (src / "tuning").mkdir()
    policy = src / "tuning/calibration.json"
    policy.write_text('{"HYBRID_CALIBRATION_STEPS": 5}')
    previous = _fingerprint(src)
    policy.write_text('{"HYBRID_CALIBRATION_STEPS": 6}')
    assert _fingerprint(src) != previous
