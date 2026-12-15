import numpy as np

from . import offsets


def test_axial_alignment_with_no_offsets_or_beam_extension_coupling():
    params = offsets.PARAMETERS | {"end": [4, 0], "offsets": [0] * 4}
    tangent = offsets.analytical(params)
    assert tangent[0, 0] == params["area"] * params["modulus"] / 4
    np.testing.assert_allclose(tangent[0, 1:], [0, 0])
    np.testing.assert_allclose(tangent[1:, 0], [0, 0])


def test_corrupted_reported_stiffness_fails_despite_correct_force_derivative():
    case = offsets.CASES[1]
    expected = offsets.analytical(case.parameters)
    corrupted = expected.copy()
    corrupted[2, 2] += 3.5

    class Runner:
        def tcl(self, script):
            if "[printA -ret]" in script:
                return corrupted.ravel().tolist()
            motion = np.array(
                [
                    float(line.split()[-1])
                    for line in script.splitlines()
                    if line.startswith("sp 2 ")
                ]
            )
            return [*motion, 0.0, 0.0, 0.0, *(expected @ motion)]

    claims = offsets.audit(case, Runner())
    assert claims["analytical_force_derivative"]["verdict"] == "pass"
    assert claims["reported_tangent"]["verdict"] == "contradicted"


def test_unresolved_force_derivative_is_inconclusive():
    case = offsets.CASES[1]
    expected = offsets.analytical(case.parameters)

    class Runner:
        def tcl(self, script):
            if "[printA -ret]" in script:
                return expected.ravel().tolist()
            motion = np.array(
                [
                    float(line.split()[-1])
                    for line in script.splitlines()
                    if line.startswith("sp 2 ")
                ]
            )
            force = expected @ motion + 1.0e11 * motion**3
            return [*motion, 0.0, 0.0, 0.0, *force]

    claims = offsets.audit(case, Runner())
    assert all(claim["verdict"] == "inconclusive" for claim in claims.values())
