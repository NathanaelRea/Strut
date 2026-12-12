import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def parity(monkeypatch):
    for name in (
        "STRUT_PARITY_CASES",
        "STRUT_PARITY_PROFILE",
        "STRUT_RUN_ALL_CASES",
        "STRUT_RUN_SOURCE_EXAMPLES",
    ):
        monkeypatch.delenv(name, raising=False)
    path = Path(__file__).resolve().parents[1] / "validation" / "test_parity_cases.py"
    spec = importlib.util.spec_from_file_location("strut_parity_cases", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pr_defers_only_reviewed_cases_with_enabled_representatives(
    parity, monkeypatch
):
    added = parity._validation_root() / "new_case" / "direct_tcl_case.json"
    full = parity._selected_case_paths() + [added]
    monkeypatch.setattr(parity, "_enabled_case_paths", lambda: full)
    monkeypatch.setenv("STRUT_PARITY_PROFILE", "pr")

    pr = parity._selected_case_paths()
    assert added in pr
    deferred = {path.parent.name for path in full if path not in pr}
    assert deferred == parity._PR_REPRESENTATIVES.keys()
    assert set(parity._PR_REPRESENTATIVES.values()) <= {path.parent.name for path in pr}

    name = "gallery_validation_basic_test_sdof"
    representative = parity._PR_REPRESENTATIVES[name]
    full[:] = [path for path in full if path.parent.name != representative]
    assert name in {path.parent.name for path in parity._selected_case_paths()}


def test_all_and_named_selection_override_pr_filter(parity, monkeypatch):
    monkeypatch.setenv("STRUT_PARITY_PROFILE", "pr")
    monkeypatch.setenv("STRUT_RUN_ALL_CASES", "1")
    assert parity._selected_case_paths() == parity._enabled_case_paths()

    deferred = "gallery_validation_basic_test_sdof"
    monkeypatch.setenv("STRUT_PARITY_CASES", deferred)
    assert parity._selected_case_paths() == [parity._resolve_named_case_path(deferred)]
