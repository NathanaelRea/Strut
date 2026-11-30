from std.collections import Array
from std.testing import assert_almost_equal
from elements.shell_asd_t3 import ASDT3SecStif


def main() raises:
    var damping = ASDT3SecStif(0.02, 0.1, 1.0, 0)
    var stress = Array[Float64, 8](fill=3.0)
    var stiffness = Array[Float64, 64](fill=5.0)

    damping.set_step(0.0, 0.2, 0.75)
    damping.apply(0, stress, stiffness)
    assert_almost_equal(stress[0], 3.0)
    assert_almost_equal(stiffness[0], 5.0)
    assert_almost_equal(damping.current[0][0], 0.0)

    damping.set_step(0.01, 0.05, 0.75)
    damping.apply(0, stress, stiffness)
    assert_almost_equal(damping.current[0][0], 3.0)
    damping.committed = damping.current.copy()

    stress = Array[Float64, 8](fill=4.0)
    damping.set_step(0.01, 0.2, 0.75)
    damping.apply(0, stress, stiffness)
    assert_almost_equal(stress[0], 5.5)
    assert_almost_equal(stiffness[0], 15.0)
    assert_almost_equal(damping.current[0][0], 4.0)

    stress = Array[Float64, 8](fill=2.0)
    stiffness = Array[Float64, 64](fill=5.0)
    damping.apply(2, stress, stiffness)
    assert_almost_equal(stress[0], 5.0)
    assert_almost_equal(damping.current[2][0], 2.0)
    assert_almost_equal(damping.committed[2][0], 0.0)

    damping.set_step(0.0, 0.2, 0.75, retain_force=True)
    stress = Array[Float64, 8](fill=4.0)
    stiffness = Array[Float64, 64](fill=5.0)
    damping.apply(0, stress, stiffness)
    assert_almost_equal(stress[0], 5.5)
    assert_almost_equal(stiffness[0], 5.0)
