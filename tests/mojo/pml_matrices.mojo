from std.collections import List
from std.math import abs
from std.testing import assert_true

from elements.continuum import ContinuumVector
from elements.pml import PMLElement, PMLProperties


def main() raises:
    var points: List[ContinuumVector] = [
        ContinuumVector(0.0, -2.0, 0.0, 0.0),
        ContinuumVector(1.0, -2.0, 0.0, 0.0),
        ContinuumVector(1.0, -1.0, 0.0, 0.0),
        ContinuumVector(0.0, -1.0, 0.0, 0.0),
    ]
    var p = PMLProperties(fill=0.0)
    p[0] = 100_000.0
    p[1] = 0.25
    p[2] = 1.8
    p[4] = 1.0
    p[5] = 2.0
    p[6] = 0.001
    p[7] = 10.0
    p[8] = 1.0
    var pml = PMLElement(0, points, p, "PML2D")
    var relocated = PMLElement(0, points, p, "PML2D_12")
    var alpha = 4.5
    var beta = alpha * 750.0
    assert_true(abs(pml.mass[0] - p[2] * (1.0 / 9.0 + alpha / 15.0)) < 1.0e-12)
    assert_true(abs(pml.damping[0] - p[2] * beta / 15.0) < 1.0e-10)
    assert_true(abs(pml.stiffness[2] + beta / 10.0) < 1.0e-10)
    assert_true(abs(relocated.stiffness[8] - pml.stiffness[2]) < 1.0e-12)
    assert_true(abs(relocated.mass[8 * 20 + 8] - pml.mass[2 * 20 + 2]) < 1.0e-12)

    # Inside the regular domain the stretches vanish and type 1 adds the
    # usual plane-strain elastic stiffness and consistent displacement mass.
    p[3] = 1.0
    p[8] = 3.0
    var regular = PMLElement(0, points, p, "PML2D")
    assert_true(abs(regular.stiffness[0] - (120_000.0 + 40_000.0) / 3.0) < 1.0e-8)
    assert_true(abs(regular.mass[0] - p[2] / 9.0) < 1.0e-12)
    assert_true(regular.stiffness[2] == 0.0)
