from std.collections import Array
from std.testing import assert_almost_equal
from materials.pm4sand import (
    PM4SandState,
    PM4SandTensor,
    pm4sand_definition,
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

    # One material point from the confined quad fixture. Prescribe the
    # reference strain so the material check is independent of equilibrium.
    var parameters = Array[Float64, 28](fill=0.0)
    var input: List[Float64] = [
        0.55,
        500.0,
        0.5,
        1.8,
        101.3,
        -1.0,
        0.8,
        0.5,
        0.5,
        0.1,
        -1.0,
        -1.0,
        250.0,
        -1.0,
        33.0,
        0.3,
        2.0,
        -1.0,
        -1.0,
        10.0,
        1.5,
        0.01,
        -1.0,
        -1.0,
        5.0,
        0.0,
        1e-8,
        1e-8,
    ]
    for i in range(len(input)):
        parameters[i] = input[i]
    var model = PM4SandState(pm4sand_definition(parameters))
    model.set_trial(PM4SandTensor(0.0, -0.00050204484557890279, 0.0, 0.0), True)
    model.commit(True)
    model.initialize_from_commit(False)
    var confinement: List[Float64] = [
        -0.00054077787791241495,
        -0.00057846670091324349,
        -0.00061519145567841716,
        -0.00065102253018672245,
    ]
    for y in confinement:
        model.set_trial(PM4SandTensor(0.0, y, 0.0, 0.0), False)
        model.commit(False)
    model.set_trial(PM4SandTensor(0.0, -0.00067425350209834802, 0.0005, 0.0), False)
    model.commit(False)
    var response = model.stress()
    assert_almost_equal(response[0], -51.434076489286184)
    assert_almost_equal(response[1], -109.00000103153565)
    assert_almost_equal(response[2], 9.2774081774497894)
