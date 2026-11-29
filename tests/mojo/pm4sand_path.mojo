from std.testing import assert_almost_equal
from materials.pm4sand import (
    PM4SandTensor,
    pm4sand_elastic_moduli,
    pm4sand_elastic_stress_increment,
    pm4sand_initialize_stress,
    pm4sand_state_parameter,
    pm4sand_yield,
    pm4sand_yield_normal,
)


def main() raises:
    var stress = PM4SandTensor(100.0, 100.0, 0.0, 0.0)
    var alpha = PM4SandTensor(0.0)
    assert_almost_equal(pm4sand_yield(stress, alpha, 0.01), -0.7071067811865476)
    stress[2] = 0.5
    assert_almost_equal(pm4sand_yield(stress, alpha, 0.01), 0.0)
    assert_almost_equal(pm4sand_yield_normal(stress, alpha)[2], 0.7071067811865476)
    assert_almost_equal(pm4sand_yield_normal(PM4SandTensor(0.0), alpha)[2], 0.7071067811865476)

    var moduli = pm4sand_elastic_moduli(stress, True, 500.0, 100.0, 0.5, 0.25)
    assert_almost_equal(moduli[0], 83333.33333333333)
    assert_almost_equal(moduli[1], 50000.0)
    var increment = pm4sand_elastic_stress_increment(
        PM4SandTensor(0.0, 0.001, 0.002, 0.0), moduli[0], moduli[1]
    )
    assert_almost_equal(increment[0], 50.0)
    assert_almost_equal(increment[1], 150.0)
    assert_almost_equal(increment[2], 100.0)

    var unloaded = pm4sand_elastic_moduli(PM4SandTensor(0.0), False, 500.0, 100.0, 4.0, 0.25)
    assert_almost_equal(unloaded[1], 10000.0)
    assert_almost_equal(pm4sand_state_parameter(0.55, 0.0, 1.0, 100.0, 10.0, 1.5), -0.4)

    var low_pressure = pm4sand_initialize_stress(PM4SandTensor(0.0), 0.5, 1.0, 0.01)
    assert_almost_equal(low_pressure.stress[0], 0.5)
    assert_almost_equal(low_pressure.offset[0], -0.5)
    assert_almost_equal(low_pressure.backstress[0], 0.0)

    var initial = pm4sand_initialize_stress(PM4SandTensor(100.0, 100.0, 75.0, 0.0), 0.5, 1.0, 0.01)
    assert_almost_equal(initial.stress[2], 50.0)
    assert_almost_equal(initial.offset[2], 25.0)
    assert_almost_equal(initial.backstress[2], 0.495)
