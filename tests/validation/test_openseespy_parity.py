import importlib
import json
import os
import sys
from importlib.metadata import PackageNotFoundError, distribution
from subprocess import TimeoutExpired

import pytest
from opensees_source_python import (
    FULL_BEARING_CASE,
    INVENTORY,
    MPI_LAUNCHER_ENV,
    SOURCE_FIXTURE,
    SOURCE_MPI_CASE,
    SOURCE_ROOT,
    SOURCE_UNBENCHMARKABLE,
    source_examples,
)
from openseespy_examples import (
    DOCS_ROOT,
    EXAMPLE_HEAVY,
    EXAMPLE_TIMEOUTS,
    EXAMPLE_XFAIL,
    HELPERS,
    LIVE_EXAMPLES,
    MPI_EXAMPLES,
    REFERENCE_ERRORS,
    default_examples,
    examples,
    stored_examples,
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


@pytest.fixture(scope="session")
def python_numerics(tmp_path_factory):
    """Use the same BLAS and LAPACK for both sides of the live comparisons."""
    from setup_superlu import library_dir

    if sys.platform != "linux" or CPU_ENV.get("STRUT_LAPACK_LIBRARY"):
        return CPU_ENV
    try:
        lib = distribution("openseespylinux").locate_file("openseespylinux/lib")
    except PackageNotFoundError:
        return CPU_ENV
    names = ("libblas.so.3", "liblapack.so.3")
    if not all((lib / name).is_file() for name in names):
        return CPU_ENV
    # Mirror the Tcl parity harness. Only share the two numerical libraries,
    # leaving the engine and its other runtime dependencies isolated.
    shim = tmp_path_factory.mktemp("netlib")
    for name in names:
        (shim / name).symlink_to(lib / name)
    paths = [str(shim)]
    # The runner may only offer SuperLU 7. Use the same supported ABI
    # as Tcl parity, without opting into its elimination-tree reuse.
    superlu = library_dir()
    if (superlu / "libsuperlu.so.6").is_file():
        paths.append(str(superlu))
    if CPU_ENV.get("LD_LIBRARY_PATH"):
        paths.append(CPU_ENV["LD_LIBRARY_PATH"])
    return {
        **CPU_ENV,
        "LD_LIBRARY_PATH": os.pathsep.join(paths),
        "STRUT_LAPACK_LIBRARY": str(shim / "liblapack.so.3"),
    }


def test_openseespy_reference_inventory():
    assert DOCS_ROOT.is_dir(), (
        "Run uv run scripts/setup_reference_data.py install --fixtures-only"
    )
    sources = sorted(DOCS_ROOT.rglob("*.py"))
    expected_files = {path for path in sources if path.name not in HELPERS}
    assert set(examples().values()) == expected_files
    assert not (EXAMPLE_HEAVY.keys() & REFERENCE_ERRORS.keys())
    assert (
        REFERENCE_ERRORS.keys()
        | EXAMPLE_HEAVY.keys()
        | EXAMPLE_XFAIL.keys()
        | MPI_EXAMPLES
    ) <= examples().keys()
    assert LIVE_EXAMPLES <= set(default_examples())
    assert sorted(path.stem for path in REFERENCES.glob("*.json")) == sorted(
        [*cases(), *stored_examples()]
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


@pytest.mark.parametrize("second_component", [-2.0, 2.0, -3.0, -2])
def test_node_eigenvector_uses_one_sign_per_mode_and_solve(second_component):
    solve = {"name": "eigen", "args": [2], "return": [1.0, 2.0]}

    def query(node, mode, value, *dof):
        return {"name": "nodeEigenvector", "args": [node, mode, *dof], "return": value}

    def trace(first_component, second_component):
        return Capture(
            [
                solve,
                query(1, 1, [0.0, 0.0]),
                query(2, 1, [first_component, 0.0]),
                query(2, 2, [1.0, 0.0]),
                query(3, 1, second_component, 1),
                solve,
                query(2, 1, [1.0, 0.0]),
            ],
            {},
            "",
            "",
        )

    errors = compare(trace(1.0, 2.0), trace(-1.0, second_component))
    assert (errors == []) == (
        type(second_component) is float and second_component == -2
    )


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


@pytest.mark.parametrize("case", sorted(REFERENCE_ERRORS))
def test_openseespy_docs_reference_rejection(case, tmp_path):
    require_reference_backend()
    with pytest.raises(RuntimeError) as error:
        capture(case, REFERENCE_BACKEND, tmp_path, env=CPU_ENV)
    lines = str(error.value).splitlines()
    assert lines[0] == f"{case} under {REFERENCE_BACKEND} exited with status 1"
    assert REFERENCE_ERRORS[case] in lines
    assert "opensees.OpenSeesError: See stderr output" in lines


def example_params():
    for case in sorted(examples().keys() - MPI_EXAMPLES - REFERENCE_ERRORS.keys()):
        marks = []
        if case in EXAMPLE_HEAVY:
            marks.append(pytest.mark.nondefault_example)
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
def test_openseespy_docs_examples(case, strut_backend, tmp_path, python_numerics):
    if case in EXAMPLE_HEAVY or case in LIVE_EXAMPLES:
        require_reference_backend()
        baseline = tmp_path / "baseline"
        baseline.mkdir()
        try:
            expected = capture(
                case,
                REFERENCE_BACKEND,
                baseline,
                timeout=EXAMPLE_TIMEOUTS.get(case, 180),
                env=CPU_ENV,
            )
        except TimeoutExpired:
            if case in LIVE_EXAMPLES:
                raise
            pytest.skip("OpenSeesPy did not finish in the 180-second opt-in window")
    else:
        expected = reference(case)
    actual_path = tmp_path / "actual"
    actual_path.mkdir()
    try:
        actual = capture(
            case,
            strut_backend,
            actual_path,
            env=python_numerics,
            timeout=EXAMPLE_TIMEOUTS.get(case, 180 if case in EXAMPLE_HEAVY else 60),
        )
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


@pytest.mark.source_example
@pytest.mark.requires_pinned_fixtures(SOURCE_FIXTURE)
def test_opensees_source_python_snapshot_files():
    entries = json.loads(INVENTORY.read_text())
    assert {path for path in entries if path.endswith(".py")} == {
        path.relative_to(SOURCE_ROOT).as_posix() for path in SOURCE_ROOT.rglob("*.py")
    }


def test_opensees_source_python_inventory():
    entries = json.loads(INVENTORY.read_text())
    names = [
        case
        for path, entry in entries.items()
        if path.endswith(".py") and isinstance(entry, list)
        for case in entry
    ]
    assert len(names) == len(set(names))
    assert SOURCE_UNBENCHMARKABLE.keys() <= source_examples().keys()


@pytest.fixture(scope="session")
def source_reference_backend():
    require_reference_backend()
    return REFERENCE_BACKEND


@pytest.mark.source_example
@pytest.mark.requires_pinned_fixtures(SOURCE_FIXTURE)
@pytest.mark.parametrize(
    "case", sorted(source_examples().keys() - {FULL_BEARING_CASE, SOURCE_MPI_CASE})
)
def test_opensees_source_python_examples(
    case, source_reference_backend, strut_backend, tmp_path
):
    baseline = tmp_path / "reference"
    baseline.mkdir()
    expected = capture(case, source_reference_backend, baseline, env=CPU_ENV)
    if case == "source_solverdomainchange":
        # The release accepts the example but fails at UmfPack's domain resizing.
        # Keep the prescribed assertions for every other upstream solver.
        assert "failed UmfPack first change: analyze: -1 != 0" in expected.stdout
        assert "failed UmfPack second change: analyze: -1 != 0" in expected.stdout
        assert all(
            line.startswith("  failed UmfPack ")
            for line in expected.stdout.splitlines()
            if "failed" in line
        )
    actual_path = tmp_path / "actual"
    actual_path.mkdir()
    actual = capture(case, strut_backend, actual_path, env=CPU_ENV)
    failures = compare(expected, actual)
    assert not failures, "\n".join([*failures, actual.stdout, actual.stderr])


if launcher := os.getenv(MPI_LAUNCHER_ENV):

    @pytest.mark.parametrize(
        "case",
        [
            pytest.param(
                SOURCE_MPI_CASE,
                marks=pytest.mark.requires_pinned_fixtures(SOURCE_FIXTURE),
            ),
            *sorted(MPI_EXAMPLES),
        ],
    )
    def test_opensees_source_python_mpi(
        case, source_reference_backend, strut_backend, tmp_path
    ):
        baseline = tmp_path / "reference"
        baseline.mkdir()
        actual_path = tmp_path / "actual"
        actual_path.mkdir()
        options = {"env": CPU_ENV, "mpi_launcher": launcher}
        expected = capture(case, source_reference_backend, baseline, **options)
        actual = capture(case, strut_backend, actual_path, **options)
        failures = compare(expected, actual)
        assert not failures, "\n".join([*failures, actual.stdout, actual.stderr])
