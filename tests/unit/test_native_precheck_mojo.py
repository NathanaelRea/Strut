import subprocess
from pathlib import Path

import pytest

from scripts.mojo_target import mojo_build_args, mojo_include_args, mojo_target_args

pytestmark = pytest.mark.self_compiling_mojo


@pytest.fixture(scope="module")
def precheck_driver(tmp_path_factory):
    root = Path(__file__).resolve().parents[2]
    binary = tmp_path_factory.mktemp("native_precheck") / "native_precheck"
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "build",
            "--Werror",
            *mojo_target_args(),
            *mojo_build_args(),
            *mojo_include_args(),
            str(root / "tests/mojo/native_precheck_case.mojo"),
            "-o",
            str(binary),
        ],
        cwd=root,
        check=True,
    )
    return binary


def _run_precheck(driver: Path, case_json: str, include_recorders: bool):
    return subprocess.run(
        [driver, case_json, str(int(include_recorders))],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )


def test_native_precheck_allows_rigid_diaphragm(precheck_driver):
    proc = _run_precheck(
        precheck_driver,
        '{"model":{"ndm":2,"ndf":3},"nodes":[],"elements":[],"analysis":{"type":"static_linear","constraints":"Transformation"},"mp_constraints":[{"type":"rigidDiaphragm","perp_dirn":3}]}',
        include_recorders=True,
    )

    assert proc.returncode == 0, proc.stdout


def test_native_precheck_rejects_invalid_rigid_diaphragm_perp_dirn(precheck_driver):
    proc = _run_precheck(
        precheck_driver,
        '{"model":{"ndm":2,"ndf":3},"nodes":[],"elements":[],"analysis":{"type":"static_linear","constraints":"Transformation"},"mp_constraints":[{"type":"rigidDiaphragm","perp_dirn":4}]}',
        include_recorders=True,
    )

    assert proc.returncode != 0
    assert "rigidDiaphragm perp_dirn must be in 1..3" in proc.stdout


def test_native_precheck_rejects_rigid_diaphragm_on_incompatible_model(precheck_driver):
    proc = _run_precheck(
        precheck_driver,
        '{"model":{"ndm":2,"ndf":2},"nodes":[],"elements":[],"analysis":{"type":"static_linear","constraints":"Transformation"},"mp_constraints":[{"type":"rigidDiaphragm","perp_dirn":3}]}',
        include_recorders=True,
    )

    assert proc.returncode != 0
    assert "rigidDiaphragm requires a 3D/6DOF or 2D/3DOF model" in proc.stdout


def test_native_precheck_rejects_unsupported_recorders_when_enabled(precheck_driver):
    proc = _run_precheck(
        precheck_driver,
        '{"model":{"ndm":2,"ndf":3},"nodes":[],"elements":[],"analysis":{"type":"static_linear"},"recorders":[{"type":"unsupported_recorder"}]}',
        include_recorders=True,
    )

    assert proc.returncode != 0
    assert "unsupported recorder type" in proc.stdout


def test_native_precheck_skips_recorders_for_compute_only(precheck_driver):
    proc = _run_precheck(
        precheck_driver,
        '{"model":{"ndm":2,"ndf":3},"nodes":[],"elements":[],"analysis":{"type":"static_linear"},"recorders":[{"type":"unsupported_recorder"}]}',
        include_recorders=False,
    )

    assert proc.returncode == 0, proc.stdout
