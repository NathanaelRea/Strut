from __future__ import annotations

import functools
import importlib.util
import os
from pathlib import Path, PurePosixPath

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup_reference_data.py"
_INSTALL_COMMAND = "uv run scripts/setup_reference_data.py install --fixtures-only"

# pytest imports test modules before it can apply -m. These suites import
# strut._native during collection and run in the post-build unit job.
if os.getenv("STRUT_FORBID_SOLVER_BUILD") == "1":
    collect_ignore = [
        "unit/test_line_mesh.py",
        "unit/test_openseespy.py",
        "unit/test_python_element_factories.py",
        "unit/test_python_iga.py",
        "unit/test_python_ndtest.py",
        "unit/test_python_print_model.py",
        "unit/test_python_wall_sections.py",
        "unit/test_python_warping_beams.py",
        "unit/test_quad_mesh.py",
        "unit/test_single_rank.py",
    ]


@functools.cache
def _setup_reference_data():
    spec = importlib.util.spec_from_file_location("strut_setup_reference_data", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _overlaps(entry_path: str, prefixes: tuple[str, ...]) -> bool:
    if not prefixes:
        return True
    path = PurePosixPath(entry_path)
    for raw in prefixes:
        prefix = PurePosixPath(raw)
        # A file under the prefix, or a tree that contains the prefix.
        if path.is_relative_to(prefix) or prefix.is_relative_to(path):
            return True
    return False


@functools.cache
def missing_pinned_fixtures(prefixes: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Problems with pinned downloads under ``tests/fixtures/opensees/<prefix>``.

    Empty ``prefixes`` checks every pinned file and tree.
    """
    setup = _setup_reference_data()
    manifest = setup.load_manifest()
    problems = []
    for entry in manifest["files"]:
        if _overlaps(entry["path"], prefixes):
            status = setup.file_status(entry)
            if status:
                problems.append(f"tests/fixtures/opensees/{entry['path']}: {status}")
    selected_paths = {tree["path"] for tree in setup.selected_trees(manifest)}
    for entry in manifest["trees"]:
        # Broad bundle markers can cover siblings of the opt-in examples.
        # Require an optional tree only when the marker points into that tree.
        if entry["path"] not in selected_paths and not any(
            PurePosixPath(prefix).is_relative_to(entry["path"]) for prefix in prefixes
        ):
            continue
        if _overlaps(entry["path"], prefixes):
            status = setup.tree_status(entry)
            if status:
                problems.append(f"tests/fixtures/opensees/{entry['path']}/: {status}")
    return tuple(problems)


def pytest_sessionstart(session: pytest.Session) -> None:
    for bundle in _setup_reference_data().generated_bundles():
        bundle.ensure_bundle()


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "nondefault_example: OpenSeesPy documentation script excluded from the default run",
    )
    config.addinivalue_line(
        "markers",
        "source_example: workload enabled by STRUT_RUN_SOURCE_EXAMPLES=1",
    )
    config.addinivalue_line(
        "markers",
        "self_compiling_mojo: builds a standalone Mojo program without CI solver artifacts",
    )
    config.addinivalue_line(
        "markers",
        "requires_pinned_fixtures(*paths): skip unless the pinned downloads under "
        "tests/fixtures/opensees/<path> (all of them if no path is given) are "
        f"installed; install them with `{_INSTALL_COMMAND}`",
    )


@pytest.hookimpl(wrapper=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]):
    # Let pytest apply -m and -k before assigning the selected tests to shards.
    yield
    if os.getenv("STRUT_RUN_SOURCE_EXAMPLES", "1") != "1":
        source_examples = [
            item for item in items if item.get_closest_marker("source_example")
        ]
        if source_examples:
            items[:] = [
                item for item in items if not item.get_closest_marker("source_example")
            ]
            config.hook.pytest_deselected(items=source_examples)
    shard = os.getenv("STRUT_TEST_SHARD")
    if shard is None:
        return
    try:
        index, count = map(int, shard.split("/"))
        if not 1 <= index <= count:
            raise ValueError
    except ValueError:
        raise pytest.UsageError(
            "STRUT_TEST_SHARD must be a 1-based index/count"
        ) from None

    # Standalone Mojo tests share compilation fixtures within a file. Parity
    # cases are independent, so split their parametrizations across shards.
    keys = [
        item.nodeid.split("::", 1)[0]
        if item.get_closest_marker("self_compiling_mojo")
        else item.nodeid
        for item in items
    ]
    shard_keys = set(sorted(set(keys))[index - 1 :: count])
    selected, deselected = [], []
    for item, key in zip(items, keys, strict=True):
        (selected if key in shard_keys else deselected).append(item)
    items[:] = selected
    config.hook.pytest_deselected(items=deselected)


def pytest_runtest_setup(item: pytest.Item) -> None:
    for marker in item.iter_markers("requires_pinned_fixtures"):
        problems = missing_pinned_fixtures(tuple(str(arg) for arg in marker.args))
        if problems:
            listed = "; ".join(problems[:3])
            more = f"; ... and {len(problems) - 3} more" if len(problems) > 3 else ""
            command = _INSTALL_COMMAND
            if any(
                "/upstream/OpenSeesSource/EXAMPLES/" in problem for problem in problems
            ):
                command = f"STRUT_RUN_SOURCE_EXAMPLES=1 {command}"
            pytest.skip(
                f"pinned test fixtures not installed ({listed}{more}); run: {command}"
            )


def _fail_on_skip(report: pytest.CollectReport | pytest.TestReport) -> None:
    """Make missing dependencies visible as failures in CI."""
    if (
        os.getenv("STRUT_FAIL_ON_SKIP") == "1"
        and report.skipped
        and not hasattr(report, "wasxfail")
    ):
        path, line, reason = report.longrepr
        report.outcome = "failed"
        report.longrepr = f"{path}:{line}: unexpected skip: {reason}"


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_collectreport(report: pytest.CollectReport):
    _fail_on_skip(report)
    yield


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport():
    report = yield
    _fail_on_skip(report)
    return report
