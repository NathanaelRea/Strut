from std.collections import Array
from std.math import abs

from materials.j2_plasticity import (
    J2Definition,
    J2History,
    J2Trial,
    J2Vector,
    condense_j2_tangent,
    j2_trial,
)
from materials.thermal_isotropic import ThermalIsotropicDefinition


def thermal_j2_plate_trial(
    mat: J2Definition, committed: J2History, mut strain: J2Vector, dt: Float64
) -> J2Trial:
    var trial = j2_trial[True](mat, committed, strain, dt)
    for iteration in range(10):
        if iteration > 0:
            trial = j2_trial[True](mat, committed, strain, dt)
        strain[2] -= trial.stress[2] / trial.tangent[14]
        if abs(trial.stress[2]) <= 1.0e-8:
            break
    # The plate keeps the last thickness correction. The 3D law retains the
    # strain at which it evaluated the stress and tangent.
    condense_j2_tangent(trial.tangent, True)
    return trial^


def thermal_j2_elastic_definition(mat: J2Definition) -> ThermalIsotropicDefinition:
    var divisor = 3.0 * mat.bulk + mat.shear
    return ThermalIsotropicDefinition(
        9.0 * mat.bulk * mat.shear / divisor,
        (1.5 * mat.bulk - mat.shear) / divisor,
        0.0,
        0.0,
        0,
    )


def thermal_j2_properties(
    ambient: J2Definition,
    mut current: J2Definition,
    temperature: Float64,
    prior_elongation: Float64,
) -> Array[Float64, 2]:
    var absolute_temperature = temperature + 20.0
    var modulus = 2.0e11
    if 100.0 < absolute_temperature <= 1000.0:
        var modulus_starts = [1.0, 0.9, 0.8, 0.7, 0.6, 0.31, 0.13, 0.09, 0.0675]
        var modulus_drops = [0.1, 0.1, 0.1, 0.1, 0.29, 0.18, 0.04, 0.02, 0.00675 - 0.0045]
        var yield_starts = [1.0, 1.0, 1.0, 1.0, 0.78, 0.47, 0.23, 0.11, 0.06]
        var yield_drops = [0.0, 0.0, 0.0, 0.22, 0.31, 0.24, 0.12, 0.05, 0.02]
        var interval = 0
        while absolute_temperature > 200.0 + 100.0 * Float64(interval):
            interval += 1
        var offset = absolute_temperature - (100.0 + 100.0 * Float64(interval))
        var factor = modulus_starts[interval] - offset * modulus_drops[interval] / 100.0
        var strength = yield_starts[interval] - offset * yield_drops[interval] / 100.0
        current.bulk = ambient.bulk * factor
        current.shear = ambient.shear * factor
        current.sig0 = ambient.sig0 * strength
        modulus *= factor
        current.hardening = 0.01 * modulus / 2.8
    var elongation = prior_elongation
    if absolute_temperature <= 20.0:
        elongation = 0.0
    elif absolute_temperature <= 750.0:
        elongation = (
            -2.416e-4
            + 1.2e-5 * absolute_temperature
            + 0.4e-8 * absolute_temperature * absolute_temperature
        )
    elif absolute_temperature <= 860.0:
        elongation = 0.011
    elif absolute_temperature <= 1200.0:
        elongation = -6.2e-3 + 2.0e-5 * absolute_temperature
    return [modulus, elongation]
