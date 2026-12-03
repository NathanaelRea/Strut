import importlib
import os
from subprocess import TimeoutExpired

import pytest
from openseespy_examples import (
    DOCS_ROOT,
    EXAMPLE_HEAVY,
    EXAMPLE_SKIP,
    EXAMPLE_XFAIL,
    HELPERS,
    default_examples,
    examples,
)
from openseespy_oracle import (
    CORPUS_BLOCKERS,
    CORPUS_XFAIL,
    REFERENCE_BACKEND,
    REFERENCES,
    STRUT_BACKEND,
    Capture,
    capture,
    cases,
    compare,
    reference,
    require_reference_backend,
)

CPU_ENV = {
    **os.environ,
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "STRUT_THREADS": "1",
}


class ExpectedExampleFailure(AssertionError):
    pass


@pytest.fixture(scope="session")
def strut_backend():
    try:
        importlib.import_module(STRUT_BACKEND)
    except (ImportError, OSError) as exc:
        pytest.skip(f"{STRUT_BACKEND} is not importable: {exc}")
    return STRUT_BACKEND


def test_openseespy_reference_inventory():
    assert DOCS_ROOT.is_dir(), (
        "Run uv run scripts/setup_reference_data.py install --fixtures-only"
    )
    sources = sorted(DOCS_ROOT.rglob("*.py"))
    expected_files = {path for path in sources if path.name not in HELPERS}
    assert set(examples().values()) == expected_files
    assert not (EXAMPLE_HEAVY.keys() & EXAMPLE_SKIP.keys())
    assert (
        EXAMPLE_SKIP.keys() | EXAMPLE_HEAVY.keys() | EXAMPLE_XFAIL.keys()
    ) <= examples().keys()
    assert sorted(path.stem for path in REFERENCES.glob("*.json")) == sorted(
        [*cases(), *default_examples()]
    )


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
    ("factors", "mass", "matches"),
    [("-1 2", 5, True), ("1 2", 5, False), ("-1 2", -5, False)],
)
def test_modal_report_uses_one_sign_per_mode(tmp_path, factors, mass, matches):
    call = {"name": "modalProperties", "args": ["-file", "report"], "return": None}
    template = (
        "* 6. MODAL PARTICIPATION FACTORS:\n1 {}\n"
        "* 7. MODAL PARTICIPATION MASSES:\n1 {}\n"
    )
    ref, got = tmp_path / "reference", tmp_path / "actual"
    ref.write_text(template.format("1 -2", 5))
    got.write_text(template.format(factors, mass))
    errors = compare(
        Capture([call], {"report": ref}, "", ""),
        Capture([call], {"report": got}, "", ""),
    )
    assert (errors == []) == matches


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case,
            marks=pytest.mark.xfail(
                strict=True, raises=AssertionError, reason=CORPUS_XFAIL[case]
            ),
        )
        if case in CORPUS_XFAIL
        else case
        for case in cases()
    ],
)
def test_openseespy_parity(case, strut_backend, tmp_path):
    try:
        actual = capture(case, strut_backend, tmp_path)
    except RuntimeError as error:
        if case in CORPUS_BLOCKERS and CORPUS_BLOCKERS[case] in str(error):
            pytest.xfail(CORPUS_BLOCKERS[case])
        raise
    assert case not in CORPUS_BLOCKERS, "Remove the resolved OpenSeesPy blocker"
    failures = compare(reference(case), actual)
    assert not failures, "\n".join([*failures, actual.stdout, actual.stderr])


def example_params():
    for case in sorted(examples()):
        marks = []
        if case in EXAMPLE_SKIP:
            marks.append(pytest.mark.skip(reason=EXAMPLE_SKIP[case]))
        if case in EXAMPLE_HEAVY and os.getenv("STRUT_RUN_ALL_CASES") != "1":
            marks.append(
                pytest.mark.skip(
                    reason=EXAMPLE_HEAVY[case] + " Use run_tests.py --all."
                )
            )
        if case in EXAMPLE_XFAIL:
            marks.append(
                pytest.mark.xfail(
                    strict=True,
                    raises=ExpectedExampleFailure,
                    reason=EXAMPLE_XFAIL[case][1],
                )
            )
        yield pytest.param(case, marks=marks)


@pytest.mark.parametrize("case", list(example_params()))
def test_openseespy_docs_examples(case, strut_backend, tmp_path):
    if case in EXAMPLE_HEAVY:
        from heavy_lock import heavy_job

        require_reference_backend()
        baseline = tmp_path / "baseline"
        baseline.mkdir()
        try:
            with heavy_job(f"OpenSeesPy documentation reference {case}"):
                expected = capture(
                    case, REFERENCE_BACKEND, baseline, timeout=180, env=CPU_ENV
                )
        except TimeoutExpired:
            pytest.skip("OpenSeesPy did not finish in the 180-second opt-in window")
    else:
        expected = reference(case)
    actual_path = tmp_path / "actual"
    actual_path.mkdir()
    try:
        actual = capture(case, strut_backend, actual_path, env=CPU_ENV)
    except RuntimeError as exc:
        message = str(exc)
    else:
        failures = compare(expected, actual)
        if not failures:
            return
        message = "\n".join([*failures, actual.stdout, actual.stderr])
    if case in EXAMPLE_XFAIL and EXAMPLE_XFAIL[case][0] in message:
        raise ExpectedExampleFailure(message)
    pytest.fail(message, pytrace=False)
