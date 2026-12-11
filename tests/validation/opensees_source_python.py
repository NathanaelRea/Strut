"""Run the Python programs in the pinned OpenSees EXAMPLES snapshot."""

import json
import math
import shutil
from functools import cache
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/opensees"
SOURCE_FIXTURE = "upstream/OpenSeesSource/EXAMPLES"
SOURCE_ROOT = FIXTURES / SOURCE_FIXTURE
INVENTORY = FIXTURES / "source_examples.json"


# A test checks each diagnostic so a new failure does not inherit an old xfail.
SOURCE_STRUT_FAILURES = {
    "source_example3_3": "recorder: expected a string argument",
    "source_example5_1": "pattern missing for multiple time_series",
    "source_example6_1": "block2D: unsupported quad material or load form",
    "source_example7_1": "block2D: unsupported block2D shell section form",
    "source_example8_1": "block3D: unsupported stdBrick body force form",
    "source_bending_tri6n": "IndexError: list index out of range",
    "source_reliability_portalframe": "eleLoad: unsupported eleLoad type beamUniform",
    "source_reliability_truss2": "parameter: uniaxial J2 parameter requires a truss",
    "source_benchmark_python_sparse": "block3D: unsupported stdBrick body force form",
    "source_benchmark_python_sparse_eigen": "block3D: unsupported stdBrick body force form",
    "source_solverdomainchange": "remove: unsupported remove element requires a new domain after analyze",
}
SOURCE_MPI_CASE = "source_example_mpi_paralleltruss_explicit"
MPI_LAUNCHER_ENV = "STRUT_OPENSEESPY_MPI_LAUNCHER"
FULL_BEARING_CASE = "source_triplefrictionpendulumx_transient"
SOURCE_UNBENCHMARKABLE = {
    SOURCE_MPI_CASE: "The script requires two MPI ranks and Strut exposes one.",
    FULL_BEARING_CASE: "The full published transient is an opt-in diagnostic because the pinned wheel can crash or hang.",
    "source_reliability_portalframe": "The pinned wheel's FORM analysis does not converge.",
    "source_solverdomainchange": "The pinned wheel fails the repeated UmfPack resize assertions.",
}


def check_mpi_rank(rank, calls):
    """Check that a wheel rank solved the published two-rank truss model."""
    by_name = {call["name"]: call for call in calls}
    if (
        by_name.get("getPID", {}).get("return") != rank
        or by_name.get("getNP", {}).get("return") != 2
    ):
        raise RuntimeError(f"MPI rank {rank} did not join the two-rank domain")
    solves = [call for call in calls if call["name"] == "analyze"]
    if len(solves) != 31 or any(call.get("return") != 0 for call in solves):
        raise RuntimeError(f"MPI rank {rank} did not complete all 31 analyze calls")
    coordinates = by_name.get("nodeCoord", {})
    if coordinates.get("args") != [4] or coordinates.get("return") != [72.0, 96.0]:
        raise RuntimeError(
            f"MPI rank {rank} did not report the published node 4 coordinates"
        )
    displacement = by_name.get("nodeDisp", {})
    values = displacement.get("return", ())
    expected = (1.0257474974134223e-12, -5.12873748032998e-13)
    if (
        displacement.get("args") != [4]
        or len(values) != len(expected)
        or not all(
            math.isclose(actual, target, rel_tol=1e-8, abs_tol=1e-21)
            for actual, target in zip(values, expected)
        )
    ):
        raise RuntimeError(
            f"MPI rank {rank} returned an unexpected node 4 displacement: {displacement}"
        )


@cache
def source_examples():
    return {
        case: SOURCE_ROOT / path
        for path, cases in json.loads(INVENTORY.read_text()).items()
        if isinstance(cases, list)
        for case in cases
        if case.startswith("source_")
    }


def stage_source_example(source, workdir, case):
    workdir.mkdir()
    if source.name == "quick.in":
        shutil.copyfile(source, workdir / source.name)
        driver = Path(__file__).with_name("opensees_source_planeframe.py")
        return Path(shutil.copyfile(driver, workdir / "planeframe.py"))
    shutil.copyfile(source, script := workdir / source.name)
    name = source.stem
    if name == "Example2.1":
        shutil.copyfile(
            source.with_name("MomentCurvature.py"), workdir / "MomentCurvature.py"
        )
    elif name == "Example3.3":
        shutil.copyfile(source.with_name("ARL360.g3"), workdir / "ARL360.g3")
    elif name == "Example5.1":
        shutil.copyfile(source.with_name("RCsection.py"), workdir / "RCsection.py")
        for motion in ("tabasFN.txt", "tabasFP.txt"):
            shutil.copyfile(SOURCE_ROOT / "ExampleScripts" / motion, workdir / motion)
    elif name == "SolverDomainChange":
        shutil.copyfile(source.with_name("verify.py"), workdir / "verify.py")

    code = source.read_text()
    if name == "Example3.1":
        # Compare the gravity response in addition to the script's model dump.
        code = code[: code.rindex("wipe()")] + "nodeDisp(3)\nnodeDisp(4)\nwipe()\n"
    elif name == "bending_quad9n":
        code = code.replace("exit()", "ops.nodeDisp(2, 2)\nops.nodeDisp(3, 2)\nexit()")
    elif name == "TripleFrictionPendulumX" and case != FULL_BEARING_CASE:
        # Start above zero so the reference initializes its bearing time history.
        # The published sinusoidal phase still crashes the wheel.
        code = code.replace(
            "op.element('TripleFrictionPendulumX'",
            "op.setTime(0.01)\nop.element('TripleFrictionPendulumX'",
            1,
        )
        code = code[: code.index("op.loadConst(")].replace(
            "op.analyze(10)", "assert op.analyze(10) == 0"
        )
        code += "op.nodeDisp(2)\nop.eleForce(1)\nop.wipe()\n"
    elif name == "benchmark_python_sparse":
        # Exercise the upstream native solver branch on a bounded CPU mesh.
        code = code.replace("import cupy as cp\n", "").replace(
            "import cupyx.scipy.sparse.linalg\n", ""
        )
        return stage_benchmark(
            script,
            code,
            'row = run_benchmark("BandSPD", setup_bandspd, "RCM", 1.0, 1.0, (2, 1, 1))\n'
            "assert row.status == 0 and row.displacement_z is not None\n"
            "assert math.isfinite(row.displacement_z) and row.displacement_z != 0.0\n",
        )
    elif name == "benchmark_python_sparse_eigen":
        return stage_benchmark(
            script,
            code,
            "corner = build_solid_bar_model(2, 1, 1)\n"
            "assert corner is not None\n"
            "values = run_full_gen_lapack(5)\n"
            "assert len(values) == 5 and all(math.isfinite(v) and v > 0 for v in values)\n"
            "assert values == sorted(values)\n",
        )
    script.write_text(code)
    return script


def stage_benchmark(script, code, driver):
    # Upstream modules derive the CMake build path from three path components.
    module_dir = script.parent / "EXAMPLES" / "SolverBenchmark"
    module_dir.mkdir(parents=True)
    (module_dir / script.name).write_text(code)
    script.write_text(
        "import math\nfrom EXAMPLES.SolverBenchmark."
        + script.stem
        + " import *\n"
        + driver
    )
    return script
