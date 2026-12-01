import importlib

import pytest
from openseespy_oracle import (
    REFERENCES,
    STRUT_BACKEND,
    Capture,
    capture,
    cases,
    compare,
    reference,
)


@pytest.fixture(scope="session")
def strut_backend():
    try:
        importlib.import_module(STRUT_BACKEND)
    except (ImportError, OSError) as exc:
        pytest.skip(f"{STRUT_BACKEND} is not importable: {exc}")
    return STRUT_BACKEND


def test_openseespy_reference_inventory():
    assert cases()
    assert sorted(path.stem for path in REFERENCES.glob("*.json")) == cases()


@pytest.mark.parametrize(
    ("expected", "actual", "message"),
    [
        (0, 0.0, "expected int, got float"),
        ([0.0], [0], "expected float, got int"),
        ([0.0], {"type": "tuple", "items": [0.0]}, "expected list, got tuple"),
    ],
)
def test_openseespy_comparison_requires_exact_return_types(expected, actual, message):
    call = {"name": "nodeDisp", "args": [2, 1]}
    ref = Capture([{**call, "return": expected}], {}, "", "")
    got = Capture([{**call, "return": actual}], {}, "", "")
    (failure,) = compare(ref, got)
    assert message in failure


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case,
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "Strut's eigensolver chooses a different sign for several 3D frame modes "
                    "than OpenSees ARPACK and fullGenLapack. The oracle compares signed components."
                ),
            ),
        )
        if case == "modal_frame_3d"
        else case
        for case in cases()
    ],
)
def test_openseespy_parity(case, strut_backend, tmp_path):
    actual = capture(case, strut_backend, tmp_path)
    failures = compare(reference(case), actual)
    assert not failures, "\n".join([*failures, actual.stdout, actual.stderr])
