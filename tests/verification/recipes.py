"""Tcl drivers and independent contracts for the verification pilot.

Every script starts a fresh model. Coordinates are signed strains, section
deformations, or the free axial displacement. Responses use the conjugate
forces in the same order. Derivative contracts hold at fixed zero strain rate.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import copysign, exp, expm1, hypot, isclose


@dataclass(frozen=True)
class Case:
    """Numeric factory arguments exclude the generated tag.

    In the uniaxial tester with interval two, the odd prefix assignments
    are superseded by the even assignments, each of which commits. The
    final trial is read before a commit.
    """

    name: str
    family: str
    kind: str
    x: tuple[float, ...]
    input_scale: tuple[float, ...]
    output_scale: tuple[float, ...]
    parameters: tuple[float, ...] = ()
    prefix: tuple[float, ...] = ()
    issue: str = ""

    def __post_init__(self) -> None:
        if self.kind == "uniaxialMaterial" and len(self.prefix) % 2:
            raise ValueError(
                "A uniaxial prefix must contain complete trial/commit pairs"
            )


CASES = (
    Case("elastic", "Elastic", "uniaxialMaterial", (0.01,), (0.04,), (10,), (1000,)),
    Case(
        "yield", "ElasticPP", "uniaxialMaterial", (0.01,), (0.04,), (10,), (1000, 0.01)
    ),
    Case(
        "impact",
        "JankowskiImpact",
        "uniaxialMaterial",
        (-0.05,),
        (0.04,),
        (8,),
        (1000, 0.1, 1, -0.01, 1.5),
        issue="jankowskiimpact-returns-the-negative-of-the-stress-derivative",
    ),
    Case(
        "bwbn",
        "BWBN",
        "uniaxialMaterial",
        (0.125,),
        (0.04,),
        (2640,),
        (0.03, 24000, 1.6, 0.1, 0.5, 1, 0.4, 0.6, 0.7, 0.20, 0.001, 0.05, 1e-10, 100),
        issue="bwbn-reports-a-tangent-inconsistent-with-its-residual-derivative",
    ),
    Case(
        "bidirectional",
        "Bidirectional",
        "section",
        (0.012, 0.016),
        (0.02, 0.02),
        (10, 10),
        (1000, 10, 20, 32),
    ),
    Case(
        "parallel-flat", "trussSection", "element", (0.01,), (0.004,), (6,), (100, 200)
    ),
    Case(
        "parallel-nested",
        "trussSection",
        "element",
        (0.01,),
        (0.004,),
        (6,),
        (100, 200),
        issue="nested-parallel-sections-share-their-force-and-stiffness-workspaces",
    ),
    Case(
        "hardening-clean",
        "Hardening",
        "uniaxialMaterial",
        (0.002,),
        (0.004,),
        (2,),
        (1000, 10, 50, 50),
        (0.0005, 0.001),
    ),
    Case(
        "hardening-replaced",
        "Hardening",
        "uniaxialMaterial",
        (0.002,),
        (0.004,),
        (2,),
        (1000, 10, 50, 50),
        (0.02, 0.001),
        "hardening-can-commit-plastic-history-from-a-rejected-trial",
    ),
)


def _numbers(values: tuple[float, ...]) -> str:
    return " ".join(f"{value:.17g}" for value in values)


def script_for(case: Case, x: tuple[float, ...]) -> str:
    """Build the standalone Tcl program for one measured trial."""
    if len(x) != len(case.x):
        raise ValueError(f"{case.name} expects {len(case.x)} trial coordinates")
    parameters = _numbers(case.parameters)
    if case.kind == "uniaxialMaterial":
        strains = "".join(
            f"strainUniaxialTest {strain:.17g}\n" for strain in (*case.prefix, *x)
        )
        return (
            f"model testUniaxial 2\nuniaxialMaterial {case.family} 1 {parameters}\nuniaxialTest 1\n"
            + strains
            + 'puts "ROW [stressUniaxialTest] [tangUniaxialTest]"\n'
        )
    if case.family == "Bidirectional" and case.kind == "section":
        return f"""model sectionTest 2
section Bidirectional 1 {parameters} P Vy
sectionTest 1
strainSectionTest {_numbers(x)}
puts "ROW [stressSectionTest] [tangSectionTest]"
"""
    if case.family == "trussSection" and case.kind == "element":
        return _truss_script(case, x[0])
    raise ValueError(f"No Tcl driver for {case.kind} {case.family}")


def _truss_script(case: Case, x: float) -> str:
    """Use a unit linear load so pseudo-time is the applied axial force."""
    k1, k2 = case.parameters
    if case.name == "parallel-flat":
        children = "1 2 1 2"
    elif case.name == "parallel-nested":
        children = "3 1 2"
    else:
        raise ValueError(f"Unknown parallel section topology for {case.name}")
    return f"""model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 {k1:.17g}
uniaxialMaterial Elastic 2 {k2:.17g}
section Uniaxial 1 1 P
section Uniaxial 2 2 P
section Parallel 3 1 2
section Parallel 4 {children}
element trussSection 1 1 2 4
timeSeries Linear 1
pattern Plain 1 1 {{load 2 1 0}}
constraints Plain
numberer Plain
system FullGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator DisplacementControl 2 1 {x:.17g}
analysis Static
if {{[analyze 1] != 0}} {{error "displacement control failed"}}
set motion [nodeDisp 2 1]
set axial [eleForce 1]
set tangent [printA -ret]
reactions
puts "ROW $motion $axial $tangent [getTime %.17g] [nodeReaction 1 1] [nodeReaction 2 1]"
"""


def observe(
    case: Case, x: tuple[float, ...], run: Callable[[str], list[float]]
) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    """Read a signed force vector and a tangent with one row per force."""
    row = run(script_for(case, x))
    if case.kind == "element":
        motion, start, start_y, end, end_y, stiffness, load, support, free = row
        if not isclose(motion, x[0], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"{case.name} achieved {motion:.17g} instead of {x[0]:.17g}"
            )
        force_tol = 1e-8 * max(1, abs(load), abs(end))
        balances = (start + end, start_y, end_y, end - load, support - start, free)
        if any(abs(residual) > force_tol for residual in balances):
            raise ValueError(
                f"{case.name} failed axial force/reaction balance: {balances}"
            )
        return (end,), ((stiffness,),)

    n_force = len(case.output_scale)
    n_input = len(x)
    if len(row) != n_force * (1 + n_input):
        raise ValueError(
            f"{case.name} returned {len(row)} values for a {n_force} by {n_input} trial"
        )
    force = tuple(row[:n_force])
    tangent = tuple(
        tuple(row[offset : offset + n_input])
        for offset in range(n_force, len(row), n_input)
    )
    return force, tangent


def mass_script(density: float, read_first: bool = False) -> str:
    """One free vertical DOF with unit nodal mass and a unit area surface.

    Equal lumping adds density / 3 to the free DOF. The unit truss has axial
    stiffness 100, giving the fundamental eigenvalue 100 / (1 + density / 3).
    """
    read = "set dummy [eleForce 2]\n" if read_first else ""
    return f"""model basic -ndm 3 -ndf 3
node 1 0 0 0
node 2 2 0 0
node 3 0 1 0
node 4 0 0 -1
fix 1 1 1 0
foreach i {{2 3 4}} {{fix $i 1 1 1}}
mass 1 0 0 1
uniaxialMaterial Elastic 1 100
element truss 1 4 1 1 1
element TriSurfaceLoad 2 1 2 3 0 {density:.17g}
{read}puts "ROW [eigen -fullGenLapack 1]"
"""


def expected(case: Case) -> dict[str, tuple[float, ...]]:
    """Evaluate the applicable mathematical contracts at the baseline trial.

    Tangents are row-major. At a corner the classical tangent is omitted.
    """
    x = case.x[0]
    parameters = case.parameters
    if case.family == "Elastic":
        positive = parameters[0]
        negative = parameters[2] if len(parameters) >= 3 else positive
        stiffness = negative if x < 0 else positive
        return _scalar(
            stiffness * x, None if x == 0 and negative != positive else stiffness
        )
    if case.family == "ElasticPP":
        modulus, positive, *optional = parameters
        negative = optional[0] if optional else -positive
        origin = optional[1] if len(optional) > 1 else 0.0
        plastic = 0.0
        for committed in case.prefix[1::2]:
            predictor = committed - origin - plastic
            plastic += predictor - min(max(predictor, negative), positive)
        strain = x - origin - plastic
        stress = modulus * min(max(strain, negative), positive)
        if any(isclose(strain, limit, rel_tol=1e-14) for limit in (negative, positive)):
            return _scalar(stress)
        return _scalar(stress, modulus if negative < strain < positive else 0.0)
    if case.family == "JankowskiImpact":
        stiffness, _, _, gap, exponent = parameters
        penetration = gap - x
        if penetration > 0.0:
            return _scalar(
                -stiffness * penetration**exponent,
                stiffness * exponent * penetration ** (exponent - 1.0),
            )
        return _scalar(0.0, 0.0 if penetration < 0 or exponent > 1 else None)
    if case.family == "Hardening":
        # Isotropic expansion and linear kinematic translation under 1D
        # associative plasticity. Only the accepted member of each pair commits.
        modulus, radius, isotropic, kinematic, *optional = parameters
        if optional and optional[0] != 0.0:
            return {}
        plastic_strain = hardening = 0.0
        for strain in (*case.prefix[1::2], x):
            stress = modulus * (strain - plastic_strain)
            relative = stress - kinematic * plastic_strain
            limit = radius + isotropic * hardening
            excess = abs(relative) - limit
            if excess <= 0.0:
                tangent = modulus
            else:
                increment = excess / (modulus + isotropic + kinematic)
                signed_increment = copysign(increment, relative)
                stress -= modulus * signed_increment
                plastic_strain += signed_increment
                hardening += increment
                tangent = (
                    modulus
                    * (isotropic + kinematic)
                    / (modulus + isotropic + kinematic)
                )
        return _scalar(
            stress, None if isclose(abs(relative), limit, rel_tol=1e-14) else tangent
        )
    if case.family == "BWBN" and x > 0.0 and not case.prefix:
        return _bwbn(x, parameters)
    if case.family == "Bidirectional":
        return _bidirectional(case.x, parameters)
    if case.family == "trussSection":
        # Grouping four strain-compatible springs leaves the total energy
        # and its derivatives invariant for this unit-length axial truss.
        stiffness = 2 * sum(parameters)
        return _scalar(stiffness * x, stiffness)
    return {}


def _scalar(force: float, tangent: float | None = None) -> dict[str, tuple[float, ...]]:
    result = {"force": (force,)}
    if tangent is not None:
        result["tangent"] = (tangent,)
    return result


def _bidirectional(
    x: tuple[float, ...], parameters: tuple[float, ...]
) -> dict[str, tuple[float, ...]]:
    """Virgin-state radial return with a circular surface and linear hardening."""
    modulus, radius, isotropic, kinematic = parameters
    deformation = hypot(*x)
    trial = modulus * deformation
    if isclose(trial, radius, rel_tol=1e-14):
        return {"force": tuple(modulus * component for component in x)}
    if trial < radius:
        return {
            "force": tuple(modulus * component for component in x),
            "tangent": (modulus, 0.0, 0.0, modulus),
        }
    hardening = isotropic + kinematic
    magnitude = trial - modulus * (trial - radius) / (modulus + hardening)
    normal = tuple(component / deformation for component in x)
    radial = modulus * hardening / (modulus + hardening)
    transverse = magnitude / deformation
    return {
        "force": tuple(magnitude * component for component in normal),
        "tangent": tuple(
            transverse * (i == j) + (radial - transverse) * ni * nj
            for i, ni in enumerate(normal)
            for j, nj in enumerate(normal)
        ),
    }


def _bwbn(x: float, parameters: tuple[float, ...]) -> dict[str, tuple[float, ...]]:
    """Bisect the positive virgin residual and implicitly differentiate it.

    This checks consistency with the chosen residual in verification-probes.md.
    The supported branch has a bracket between zero and x times the initial
    factor A0. The positive-branch formula assumes a unique root, positive
    width, and a real saturation level.
    """
    alpha, modulus, n, gamma, beta, initial, q, zetas, p, shi, delta, lam, _, _ = (
        parameters
    )
    elastic = alpha * modulus
    hysteretic = (1.0 - alpha) * modulus
    psi = gamma + beta
    if (
        min(psi, initial, shi, lam) <= 0
        or n < 1
        or min(zetas, p, delta, hysteretic) < 0
        or zetas > 1.0
    ):
        return {}
    center = q * psi ** (-1.0 / n)

    def pinching(z: float) -> tuple[float, float, float, float, float]:
        energy = hysteretic * x * z
        amplitude = -zetas * expm1(-p * energy)
        width = (shi + delta * energy) * (lam + amplitude)
        u = (z - center) / width
        bell = exp(-u * u)
        return energy, amplitude, width, u, bell

    def residual(z: float) -> float:
        _, amplitude, _, _, bell = pinching(z)
        return z - x * (initial - psi * z**n) * (1.0 - amplitude * bell)

    lo, hi = 0.0, x * initial
    if residual(lo) > 0 or residual(hi) < 0:
        return {}
    for _ in range(60):
        mid = (lo + hi) / 2
        if residual(mid) > 0:
            hi = mid
        else:
            lo = mid
    z = (lo + hi) / 2

    # Differentiate H(z, energy) at fixed z or energy first, then apply
    # the chain rule for energy = hysteretic * x * z.
    energy, amplitude, width, u, bell = pinching(z)
    amplitude_e = zetas * p * exp(-p * energy)
    width_e = delta * (lam + amplitude) + (shi + delta * energy) * amplitude_e
    h = 1.0 - amplitude * bell
    h_e = -bell * (amplitude_e + 2.0 * amplitude * u * u * width_e / width)
    h_x = h_e * hysteretic * z
    h_z = 2.0 * amplitude * bell * u / width + h_e * hysteretic * x
    phi = initial - psi * z**n
    phi_z = -psi * n * z ** (n - 1)
    force = elastic * x + hysteretic * z
    g_z = 1.0 - x * (phi_z * h + phi * h_z)
    if abs(g_z) <= 1e-14:
        return _scalar(force)
    dz_dx = phi * (h + x * h_x) / g_z
    return _scalar(force, elastic + hysteretic * dz_dx)
