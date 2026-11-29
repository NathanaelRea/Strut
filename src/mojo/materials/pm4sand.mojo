from std.math import abs, log, sqrt

# PM4Sand uses xx, yy, xy in a compression-positive convention.
# The fourth SIMD lane is padding and stays zero.
comptime PM4SandTensor = SIMD[DType.float64, 4]
comptime PM4SAND_IDENTITY = PM4SandTensor(1.0, 1.0, 0.0, 0.0)
comptime PM4SAND_ROOT_HALF = 0.7071067811865476


def pm4sand_trace(tensor: PM4SandTensor) -> Float64:
    return tensor[0] + tensor[1]


def pm4sand_deviator(tensor: PM4SandTensor) -> PM4SandTensor:
    return tensor - 0.5 * pm4sand_trace(tensor) * PM4SAND_IDENTITY


def pm4sand_norm(tensor: PM4SandTensor) -> Float64:
    var shear_sq = tensor[2] * tensor[2]
    return sqrt(tensor[0] * tensor[0] + tensor[1] * tensor[1] + (shear_sq + shear_sq))


def pm4sand_yield(stress: PM4SandTensor, backstress: PM4SandTensor, m: Float64) -> Float64:
    var pressure = 0.5 * pm4sand_trace(stress)
    return pm4sand_norm(pm4sand_deviator(stress) - pressure * backstress) - (
        PM4SAND_ROOT_HALF * m * pressure
    )


def pm4sand_yield_normal(stress: PM4SandTensor, backstress: PM4SandTensor) -> PM4SandTensor:
    var pressure = 0.5 * pm4sand_trace(stress)
    if abs(pressure) < 1.0e-10:
        return PM4SandTensor(0.0, 0.0, PM4SAND_ROOT_HALF, 0.0)
    var shifted = pm4sand_deviator(stress) - pressure * backstress
    var norm = pm4sand_norm(shifted)
    return shifted / (1.0 if norm < 1.0e-10 else norm)


def pm4sand_state_parameter(
    relative_density: Float64,
    pressure: Float64,
    pressure_min: Float64,
    atmospheric_pressure: Float64,
    bolton_q: Float64,
    bolton_r: Float64,
) -> Float64:
    var clamped_pressure = max(pressure, pressure_min)
    return bolton_r / (bolton_q - log(100.0 * clamped_pressure / atmospheric_pressure)) - (
        relative_density
    )


def pm4sand_elastic_moduli(
    stress: PM4SandTensor,
    elastic_stage: Bool,
    shear_coefficient: Float64,
    atmospheric_pressure: Float64,
    pressure_min: Float64,
    poisson_ratio: Float64,
) -> Tuple[Float64, Float64]:
    # This matches the overload used by the elastic integrator.
    var shear = shear_coefficient * atmospheric_pressure
    if not elastic_stage:
        var pressure = max(0.5 * pm4sand_trace(stress), pressure_min)
        shear *= sqrt(pressure / atmospheric_pressure)
    var nu = 0.4999 if poisson_ratio == 0.5 else poisson_ratio
    var bulk = (2.0 / 3.0) * (1.0 + nu) / (1.0 - 2.0 * nu) * shear
    return (bulk, shear)


def pm4sand_elastic_stress_increment(
    strain_increment: PM4SandTensor, bulk: Float64, shear: Float64
) -> PM4SandTensor:
    var diagonal = bulk + 4.0 * (1.0 / 3.0) * shear
    var off_diagonal = bulk - 2.0 * (1.0 / 3.0) * shear
    return PM4SandTensor(
        diagonal * strain_increment[0] + off_diagonal * strain_increment[1],
        off_diagonal * strain_increment[0] + diagonal * strain_increment[1],
        shear * strain_increment[2],
        0.0,
    )


@fieldwise_init
struct PM4SandInitialStress(ImplicitlyCopyable, Movable):
    var stress: PM4SandTensor
    var offset: PM4SandTensor
    var backstress: PM4SandTensor


def pm4sand_initialize_stress(
    stress: PM4SandTensor, pressure_min: Float64, limiting_ratio: Float64, m: Float64
) -> PM4SandInitialStress:
    # Keep the external stress continuous when FirstCall puts the internal
    # stress inside the model's admissible range.
    var pressure = 0.5 * pm4sand_trace(stress)
    if pressure < pressure_min:
        var internal = pressure_min * PM4SAND_IDENTITY
        return PM4SandInitialStress(internal, stress - internal, PM4SandTensor(0.0))

    var deviator = pm4sand_deviator(stress)
    var stress_ratio = sqrt(2.0) * pm4sand_norm(deviator) / pressure
    if stress_ratio > limiting_ratio:
        var scaled_ratio = deviator / pressure * limiting_ratio / stress_ratio
        var internal = pressure * PM4SAND_IDENTITY + scaled_ratio * pressure
        var backstress = scaled_ratio * (limiting_ratio - m) / limiting_ratio
        return PM4SandInitialStress(internal, stress - internal, backstress)
    return PM4SandInitialStress(stress, PM4SandTensor(0.0), deviator / pressure)
