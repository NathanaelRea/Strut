"""Guard typed inputs for every enabled direct Tcl manifest."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from check_native_tcl import DIGESTS, ROOT, check_case, enabled_manifests
from solver_runner import find_solver

MANIFESTS = tuple(enabled_manifests())


@pytest.fixture(scope="module")
def expected_digests():
    expected = json.loads(DIGESTS.read_text())
    assert set(expected) == {manifest.parent.name for manifest in MANIFESTS}
    return expected


@pytest.fixture(scope="module")
def solver():
    return find_solver(ROOT)


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda path: path.parent.name)
def test_native_tcl_corpus(manifest, tmp_path, solver, expected_digests):
    assert (
        check_case(solver, manifest, tmp_path) == expected_digests[manifest.parent.name]
    )
