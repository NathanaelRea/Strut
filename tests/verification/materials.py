"""Energy, yield and loading-path checks with corners included explicitly."""

import numpy as np

from .properties import Experiment, check

PLASTIC = (
    "virgin_response",
    "yield_admissibility",
    "plastic_consistency",
    "unloading_modulus",
    "state_closure",
    "dissipation",
    "loop_area",
    "increment_refinement",
    "rate_independence",
)

CASES = [
    Experiment(
        "plastic-cycle",
        "uniaxialMaterial",
        "ElasticPP",
        PLASTIC,
        {"young": 2000, "yield_strain": 0.005, "amplitude": 3.5},
    ),
    Experiment(
        "zero-hardening",
        "uniaxialMaterial",
        "Steel01",
        ("perfect_plastic_limit",),
        {"young": 2000, "yield_strain": 0.005, "amplitude": 3.5},
    ),
    Experiment(
        "elastic-cycle",
        "uniaxialMaterial",
        "Elastic",
        ("elastic_path_independence", "recoverable_energy", "zero_loop_work"),
        {"young": 2400, "peak": 0.013},
    ),
]


def generate(rng, index):
    c = CASES[index % len(CASES)]
    params = {"young": 10 ** rng.uniform(3, 5)}
    if c.family == "Elastic":
        params["peak"] = 10 ** rng.uniform(-3, -1)
    else:
        params.update(
            yield_strain=10 ** rng.uniform(-3, -2), amplitude=rng.uniform(1.5, 5)
        )
    return Experiment(f"materials-{index}", c.kind, c.family, c.properties, params)


def _curve(runner, family, args, strain, speed=1.0):
    # Python setStrain commits every point. The optional rate is a separate
    # argument here, whereas Tcl strainUniaxialTest uses it for temperature.
    rates = np.sign(np.diff(strain, prepend=0.0)) * speed
    row = runner.python(f"""import importlib, sys
ops = importlib.import_module(sys.argv[1])
if sys.argv[1] == "openseespy.opensees" and ops.version() != "3.8.0":
    raise RuntimeError("Expected OpenSeesPy engine 3.8.0")
ops.wipe()
ops.model("basic", "-ndm", 1, "-ndf", 1)
ops.uniaxialMaterial({family!r}, 1, *{args!r})
ops.testUniaxialMaterial(1)
values = []
for strain, rate in zip({strain.tolist()!r}, {rates.tolist()!r}):
    ops.setStrain(strain, rate)
    values.extend([ops.getStrain(), ops.getStress()])
print("ROW", *values)
""")
    x, stress = np.asarray(row).reshape(len(strain), 2).T
    if not np.allclose(x, strain, atol=1e-14, rtol=1e-12):
        raise ValueError("Material tester did not achieve the prescribed strains")
    return stress


def _work(x, stress):
    return np.cumsum((stress[:-1] + stress[1:]) * np.diff(x) / 2)


def _cycle(ey, amplitude):
    # Warm up to +peak, then reverse to -peak and back. Include yield
    # and both ends of every elastic branch so trapezoidal work is exact.
    a = amplitude
    x = np.array([0, 1, a, a - 1, a - 2, -a, 1 - a, 2 - a, a]) * ey
    normalized = np.array([0, 1, 1, 0, -1, -1, 0, 1, 1])
    return x, normalized


def plastic_claims(x, stress, young, ey):
    fy = young * ey
    loop_work = _work(x[2:], stress[2:])[-1]
    slope = np.diff(stress)[[2, 5]] / np.diff(x)[[2, 5]]
    # Perfect plasticity has one internal coordinate, plastic strain.
    plastic = x - stress / young
    closure = check([stress[-1], plastic[-1]], [stress[2], plastic[2]])
    scale = fy * ey
    if closure["verdict"] == "pass":
        dissipation = {
            **check(min(loop_work, 0), 0, atol=scale * 1e-8),
            "work": float(loop_work),
        }
    else:
        dissipation = {
            "verdict": "inconclusive",
            "reason": "The material state did not close.",
        }
    return {
        "virgin_response": check(stress[0], 0),
        "yield_admissibility": check(max(np.max(abs(stress)) / fy - 1, 0), 0),
        "plastic_consistency": check(stress[[2, 5, 8]], [fy, -fy, fy]),
        "unloading_modulus": check(slope, [young, young]),
        "state_closure": closure,
        "dissipation": dissipation,
        "loop_area": check(loop_work, 4 * fy * (x[2] - ey), atol=scale * 1e-8),
    }


def audit(case, runner):
    p = case.parameters
    young = p["young"]
    if case.family == "Elastic":
        x = p["peak"] * np.array([0, 0.5, 1, 0.5, -1, 0.5, 0])
        stress = _curve(runner, case.family, [young], x)
        work = _work(x, stress)
        return {
            "elastic_path_independence": check(stress, young * x),
            "recoverable_energy": check(work, 0.5 * young * x[1:] ** 2),
            "zero_loop_work": check(work[-1], 0),
        }
    ey = p["yield_strain"]
    x, normalized = _cycle(ey, p["amplitude"])
    if case.family == "Steel01":
        stress = _curve(runner, case.family, [young * ey, young, 0.0], x)
        return {"perfect_plastic_limit": check(stress, young * ey * normalized)}

    def run(strain, speed=1.0):
        return _curve(runner, case.family, [young, ey], strain, speed)

    stress = run(x)
    fine = np.interp(np.arange(2 * len(x) - 1) / 2, np.arange(len(x)), x)
    return {
        **plastic_claims(x, stress, young, ey),
        "increment_refinement": check(run(fine)[::2], stress),
        "rate_independence": check(run(x, 0.02), stress),
    }
