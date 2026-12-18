"""Judge each engine against the same mathematical claims, never a reference trace."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict

from . import nd, recipes
from .runner import Runner
from .tangents import DEFAULT_STEPS, check_tangent

CASES = {case.name: case for case in (*recipes.CASES, *nd.ND_CASES)}
MASS = "surface-mass"
CONTROLS = {"parallel-nested": "parallel-flat", "hardening-replaced": "hardening-clean"}


def compare(
    actual: Iterable[float], expected: Iterable[float], *, rtol=1e-8, atol=1e-9
) -> dict:
    actual, expected = list(actual), list(expected)
    if len(actual) != len(expected) or not expected:
        raise ValueError("Missing or incompatible quantities")
    if not all(math.isfinite(v) for v in actual + expected):
        raise ValueError("Nonfinite quantity")
    errors = [abs(a - b) for a, b in zip(actual, expected)]
    matched = all(err <= atol + rtol * abs(b) for err, b in zip(errors, expected))
    return {
        "verdict": "pass" if matched else "contradicted",
        "actual": actual,
        "expected": expected,
        "max_error": max(errors),
        "atol": atol,
        "rtol": rtol,
    }


def flatten(matrix):
    return [v for row in matrix for v in row]


def audit_case(case: recipes.Case, runner: Runner) -> dict:
    is_nd = case.kind == "nDMaterial"
    adapter = nd if is_nd else recipes
    run = runner.python if is_nd else runner.tcl
    contract = nd.tangent_contract(case) if is_nd else "derivative"
    options = {
        "steps": DEFAULT_STEPS,
        "digits": 16 if is_nd else 11,
        "atol": 2e-6,
        "rtol": 2e-4,
    }

    def evaluate(x):
        return adapter.observe(case, x, run)

    sweep = check_tangent(
        evaluate, case.x, case.input_scale, case.output_scale, **options
    )
    derivative = {"contract": contract, "settings": options, **sweep}
    if contract == "diagnostic":
        derivative["slope_comparison"] = sweep["verdict"]
        derivative["verdict"] = "inconclusive"
        derivative["reason"] = (
            "The active-surface operator need not differentiate the entire substepped update."
        )
    claims = {"derivative": derivative}
    if not sweep["force"] or "repeat_force" in sweep:
        return claims

    actual = {"force": sweep["force"], "tangent": flatten(sweep["tangent"])}
    for key, target in adapter.expected(case).items():
        claims[f"analytical_{key}"] = compare(actual[key], target)

    if case.name in CONTROLS:
        control = CASES[CONTROLS[case.name]]
        baseline = recipes.observe(control, control.x, run)
        if baseline != recipes.observe(control, control.x, run):
            claims["invariance"] = {
                "verdict": "inconclusive",
                "reason": "Control repeats disagree.",
            }
        else:
            force, tangent = baseline
            claims["invariance"] = {
                "control": asdict(control),
                **compare(
                    actual["force"] + actual["tangent"], [*force, *flatten(tangent)]
                ),
            }
    return claims


def audit_mass(runner: Runner) -> dict:
    """One free DOF, EA/L = 100, nodal mass 1 and area 1 shared by three nodes."""
    claims = {}
    for density in (0, 3):
        expected = 100 / (1 + density / 3)
        observed = runner.tcl(recipes.mass_script(density))
        claims[f"eigenvalue_rho_{density}"] = compare(observed, [expected])
        if density == 3:
            # Strut live Tcl does not expose eleForce before analysis.
            if runner.engine == "opensees":
                after_read = runner.tcl(recipes.mass_script(density, read_first=True))
                claims["eigenvalue_after_read"] = compare(after_read, [expected])
                claims["query_invariance"] = compare(after_read, observed)
            else:
                claims["query_invariance"] = {
                    "verdict": "unsupported",
                    "reason": "No pre-analysis eleForce query.",
                }
    return claims
