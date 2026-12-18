"""Direct 3D stress and stiffness probes in engineering-Voigt coordinates.

Strain is ordered xx, yy, zz, xy, yz, zx with engineering shear. Stress
uses the same order with physical shear stress. The Python NDTest interface
exports the stiffness in row-major order.
"""

from collections.abc import Callable
from textwrap import dedent

from .recipes import Case

_CONSOLIDATION_STRAIN = -0.001
_PIMY = "PressureIndependMultiYield"
_PIMY_PARAMETERS = (3, 1.8, 40000.0, 120000.0, 12.0, 0.1, 0.0, 100.0, 0.0, 20)

ND_CASES = (
    Case(
        name="elastic-3d",
        family="ElasticIsotropic3D",
        kind="nDMaterial",
        parameters=(1500.0, 0.25),
        x=(0.010, 0.002, -0.003, 0.004, -0.001, 0.003),
        input_scale=(0.01,) * 6,
        output_scale=(15.0,) * 6,
    ),
    Case(
        name="pimy-elastic",
        family=_PIMY,
        kind="nDMaterial",
        parameters=_PIMY_PARAMETERS,
        prefix=(0.0, 0.000005),
        # The stage-1 stresses stay inside the first yield surface. For pure
        # shear, its radius corresponds to 2 * cohesion / (sqrt(3) * 20).
        x=(_CONSOLIDATION_STRAIN,) * 3 + (0.000009, 0.000001, -0.000002),
        input_scale=(0.00001,) * 6,
        output_scale=(0.4,) * 6,
    ),
    Case(
        name="pimy",
        family=_PIMY,
        kind="nDMaterial",
        parameters=_PIMY_PARAMETERS,
        # Stage 0 consolidates hydrostatically. Stage 1 accepts these shears
        # before the final mixed-shear trial.
        prefix=(0.0, 0.0001, 0.002),
        x=(_CONSOLIDATION_STRAIN,) * 3 + (0.0047, 0.0002, -0.0001),
        input_scale=(0.001,) * 6,
        output_scale=(40.0,) * 6,
    ),
)


def tangent_contract(case: Case) -> str:
    # After plastic loading, PIMY applies a current-surface correction to
    # the elastic matrix. Its stress update can traverse multiple surfaces.
    return "diagnostic" if case.name == "pimy" else "derivative"


def script(case: Case, x: tuple[float, ...]) -> str:
    """Generate a cold replay for either Python engine."""
    setup = dedent(
        f"""\
        import importlib
        import math
        import sys

        ops = importlib.import_module(sys.argv[1])
        if sys.argv[1] == "openseespy.opensees" and ops.version() != "3.8.0":
            raise RuntimeError("Expected OpenSeesPy engine 3.8.0")
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 3)
        ops.nDMaterial({case.family!r}, 1, *{case.parameters!r})
        """
    )
    if case.family == _PIMY:
        consolidation = (_CONSOLIDATION_STRAIN,) * 3
        setup += dedent(
            f"""\

            def accept(shear):
                strain = {consolidation!r} + (shear, 0.0, 0.0)
                ops.NDTest("SetStrain", 1, *strain)
                # GetStress integrates the trial. CommitState accepts the evaluated state.
                ops.NDTest("GetStress", 1)
                ops.NDTest("CommitState", 1)
                committed = tuple(ops.NDTest("GetStrain", 1))
                if len(committed) != len(strain) or any(
                    not math.isclose(a, b, rel_tol=0, abs_tol=1e-14)
                    for a, b in zip(committed, strain)
                ):
                    raise RuntimeError(f"Expected committed strain {{strain}}, got {{committed}}")

            prefix = {case.prefix!r}
            accept(prefix[0])
            ops.NDTest("UpdateIntegerParameter", 1, 1, 1)
            for shear in prefix[1:]:
                accept(shear)
            """
        )
    return setup + dedent(
        f"""\

        ops.NDTest("SetStrain", 1, *{x!r})
        stress = tuple(ops.NDTest("GetStress", 1))
        tangent = tuple(ops.NDTest("GetTangentStiffness", 1))
        if len(stress) != 6 or len(tangent) != 36:
            raise RuntimeError(f"Unexpected NDTest output sizes {{len(stress)}} and {{len(tangent)}}")
        print("ROW", *(stress + tangent))
        """
    )


def observe(
    case: Case, x: tuple[float, ...], run: Callable[[str], list[float]]
) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    values = run(script(case, x))
    if len(values) != 42:
        raise ValueError(
            f"Expected six stresses and 36 stiffness entries, got {len(values)}"
        )
    return tuple(values[:6]), tuple(tuple(values[i : i + 6]) for i in range(6, 42, 6))


def expected(case: Case) -> dict[str, tuple[float, ...]]:
    """Return the independent small-strain Hooke-law prediction."""
    if tangent_contract(case) == "diagnostic":
        return {}

    if case.family == _PIMY:
        _, _, shear, bulk, *_ = case.parameters
    else:
        young, poisson = case.parameters
        shear = young / (2 * (1 + poisson))
        bulk = young / (3 * (1 - 2 * poisson))
    mean_strain = sum(case.x[:3]) / 3
    normal = tuple(
        3 * bulk * mean_strain + 2 * shear * (strain - mean_strain)
        for strain in case.x[:3]
    )
    force = normal + tuple(shear * strain for strain in case.x[3:])

    lame = bulk - 2 * shear / 3
    diag = lame + 2 * shear
    tangent = (
        (diag, lame, lame, 0.0, 0.0, 0.0),
        (lame, diag, lame, 0.0, 0.0, 0.0),
        (lame, lame, diag, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, shear, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, shear, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, shear),
    )
    return {"force": force, "tangent": tuple(value for row in tangent for value in row)}
