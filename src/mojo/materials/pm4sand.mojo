from std.collections import Array
from materials.pm4silt import PM4SiltProperties
from materials.stress_density import StressDensityParameters, StressDensityState
from std.ffi import external_call
from std.math import abs, asin, floor, sin, sqrt


# Use the scalar libm routines and operation order used by OpenSees. The
# adaptive integration can amplify rounding through its reversal history.
def exp(value: Float64) -> Float64:
    return external_call["exp", Float64](value)


def log(value: Float64) -> Float64:
    return external_call["log", Float64](value)


def pow(base: Float64, exponent: Float64) -> Float64:
    if exponent == 2.0:
        return base * base
    return external_call["pow", Float64](base, exponent)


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


def _dot(a: PM4SandTensor, b: PM4SandTensor) -> Float64:
    return a[0] * b[0] + a[1] * b[1] + (a[2] * b[2] + a[2] * b[2])


@fieldwise_init
struct PM4SandFlowProperties(ImplicitlyCopyable, Movable):
    var atmospheric_pressure: Float64
    var bolton_q: Float64
    var bolton_r: Float64
    var critical_ratio: Float64
    var bounding_exponent: Float64
    var dilation_exponent: Float64
    var yield_ratio: Float64
    var fabric_limit: Float64
    var hardening: Float64
    var fabric_hardening: Float64
    var dilation_scale: Float64
    var dilation_rotation: Float64
    var fabric_dilation: Float64
    var contraction: Float64


@fieldwise_init
struct PM4SandFlowHistory(ImplicitlyCopyable, Movable):
    var pressure_min: Float64
    var dilation_pressure_min: Float64
    var fabric_pressure: Float64
    var fabric_peak: Float64
    var fabric_accumulated: Float64
    var stress_ratio: Float64
    var apparent_reversal: PM4SandTensor
    var true_reversal: PM4SandTensor
    var previous_reversal: PM4SandTensor
    var fabric_at_reversal: PM4SandTensor


@fieldwise_init
struct PM4SandFlow(ImplicitlyCopyable, Movable):
    var normal: PM4SandTensor
    var direction: PM4SandTensor
    var bounding_distance: PM4SandTensor
    var dilation_backstress: PM4SandTensor
    var hardening: Float64
    var plastic_modulus: Float64
    var dilatancy: Float64
    var bounding_ratio: Float64
    var dilation_ratio: Float64


def pm4sand_flow(
    props: PM4SandFlowProperties,
    history: PM4SandFlowHistory,
    stress: PM4SandTensor,
    alpha: PM4SandTensor,
    fabric: PM4SandTensor,
    shear: Float64,
    relative_density: Float64,
    silt: Optional[PM4SiltProperties] = None,
) -> PM4SandFlow:
    var p = max(0.5 * pm4sand_trace(stress), history.pressure_min)
    var ksi = pm4sand_state_parameter(
        relative_density,
        p,
        history.pressure_min,
        props.atmospheric_pressure,
        props.bolton_q,
        props.bolton_r,
    )
    var nb = props.bounding_exponent
    var nd = props.dilation_exponent
    var mb = props.critical_ratio * exp(-nb * ksi if ksi <= 0.0 else -nb / 4.0 * ksi)
    var md = props.critical_ratio * exp(nd * ksi if ksi <= 0.0 else nd * 4.0 * ksi)
    if silt:
        ref variant = silt.value()
        ksi = variant.state_parameter(relative_density, p, props.atmospheric_pressure)
        var ratios = variant.surface_ratios(ksi, p, props.critical_ratio, nb, nd)
        mb = ratios[0]
        md = ratios[1]
    var n = pm4sand_yield_normal(stress, alpha)
    var b = (PM4SAND_ROOT_HALF * (mb - props.yield_ratio)) * n - alpha
    var dilation_backstress = (PM4SAND_ROOT_HALF * (md - props.yield_ratio)) * n
    var zn = _dot(fabric, n)
    var zrev = _dot(history.fabric_at_reversal, n)
    var zmax = props.fabric_limit
    var zpeak = history.fabric_peak
    var zcum = history.fabric_accumulated
    var peak_1 = zpeak / (zcum + zmax / 5.0)
    var peak_2 = zpeak / (zcum + zmax / 100.0)
    if not silt:
        peak_2 = min(peak_2, 1.0 - 1e-10)
    var pressure_gap = max(history.fabric_pressure - p, 0.0)
    var pressure_fraction = pressure_gap / (pressure_gap + history.pressure_min)
    var cg1 = props.hardening / 200.0
    var bounding_normal = _dot(b, n)
    var reversal_normal = _dot(alpha - history.apparent_reversal, n)
    var apparent = max(reversal_normal, 0.0)
    var actual = max(_dot(alpha - history.true_reversal, n), 0.0)
    var cka = (
        1.0 + props.fabric_hardening / (1.0 + pow(2.5 * actual, 2.0)) * pressure_fraction * peak_1
    )
    var hardening = 1e10
    if abs(bounding_normal) >= 1e-10:
        hardening = (
            1.5
            * shear
            * props.hardening
            / p
            / (exp(apparent) - 1.0 + cg1)
            / sqrt(abs(bounding_normal))
            * cka
            / (1.0 + 2.0 * zpeak / zmax * max(bounding_normal, 0.0) * sqrt(1.0 - peak_2))
        )
        if _dot(alpha - history.previous_reversal, n) <= 0.0:
            hardening = hardening * (apparent + cg1) / (actual + cg1)
    var kp = (2.0 / 3.0) * hardening * p * bounding_normal
    var czin = max(1.0 - exp(-2.0 * abs((zrev - zn) / zmax)), 0.0)
    var rotation = max(1.0 + 2.0 * max(-zn, 0.0) / (sqrt(2.0) * zmax) * (1.0 - czin), 1.0)
    var rotated = (PM4SAND_ROOT_HALF * (md / rotation - props.yield_ratio)) * n - alpha
    var rotated_normal = _dot(rotated, n)
    var dilation_normal = _dot(dilation_backstress - alpha, n)
    var d: Float64
    if rotated_normal <= 0.0:
        var cpzp = 1.0
        if history.fabric_pressure != 0.0:
            cpzp = 1.0 / (1.0 + pow(2.5 * p / history.fabric_pressure, 5.0))
        var cpmin = 1.0 if silt else 1.0 / (1.0 + pow(history.dilation_pressure_min / p, 2.0))
        var czin2 = (1.0 + czin * (zcum - zpeak) / 3.0 / zmax) / (
            1.0 + 3.0 * czin * (zcum - zpeak) / 3.0 / zmax
        )
        var temp = pow(1.0 - max(-zn, 0.0) * PM4SAND_ROOT_HALF / zpeak, 3.0)
        var scale = (
            props.dilation_scale
            * czin2
            / (
                pow(zcum, 2.0) / zmax * temp * pow(props.fabric_dilation, 2.0) * cpzp * cpmin * czin
                + 1.0
            )
        )
        d = scale * dilation_normal
        var drot = (
            scale * max(-zn, 0.0) / (sqrt(2.0) * zmax) * rotated_normal / props.dilation_rotation
        )
        if d > drot:
            var gap = max(mb - history.stress_ratio, 0.0)
            d += (drot - d) * gap / (gap + 0.01)
        if history.pressure_min <= p and p <= 2.0 * history.pressure_min:
            d = min(
                d,
                -3.5
                * props.dilation_scale
                * max(mb - md, 0.0)
                * (2.0 * history.pressure_min - p)
                / history.pressure_min,
            )
    elif silt:
        kp = max(0.0, kp)
        var scaled_state = ksi / silt.value().compression_index
        var hp = props.contraction * exp(-0.7 + 0.2 * pow(max(3.0 - scaled_state, 0.0), 2.0))
        var c = 1.0 - peak_2
        var cdz = (1.0 - c * sqrt(2.0) * zpeak / zmax) * (zmax / (zmax + c * zcum))
        var cwet = min(
            1.0,
            1.0 / (1.0 + pow(0.02 / bounding_normal, 4.0))
            + 1.0 / (1.0 + pow(scaled_state / 0.1, 2.0)),
        )
        var adc = props.dilation_scale * (1.0 + max(zn, 0.0)) / (hp * cdz * cwet)
        var cin = max(zn, 0.0) * sqrt(2.0) / zmax
        d = min(adc * pow(reversal_normal + cin, 2.0), props.dilation_scale)
        d = d * dilation_normal / (dilation_normal + 0.10)
        d *= min(1.0, max(0.0, (p - 2.0 * history.pressure_min) / (6.0 * history.pressure_min)))
    else:
        kp = max(0.0, kp)
        var hp = props.contraction * exp(-0.7 + 7.0 * pow(max(0.5 - ksi, 0.0), 2.0))
        var c = 1.0 - peak_2
        var cdz = max(
            (1.0 - c * sqrt(2.0) * zpeak / zmax) * (zmax / (zmax + c * zcum)),
            1.0 / (1.0 + zmax / 2.0),
        )
        var adc = props.dilation_scale * (1.0 + max(zn, 0.0)) / hp / cdz
        var cin = 2.0 * max(zn, 0.0) / sqrt(2.0) / zmax
        d = min(adc * pow(reversal_normal + cin, 2.0), 1.5 * props.dilation_scale)
        d = d * dilation_normal / (dilation_normal + 0.16)
        d *= min(1.0, max(0.0, (p - 2.0 * history.pressure_min) / (16.0 * history.pressure_min)))
    return PM4SandFlow(
        n, (1.0 / 3.0 * d) * PM4SAND_IDENTITY + n, b, dilation_backstress, hardening, kp, d, mb, md
    )


comptime _ZERO = PM4SandTensor(0.0)
comptime _TO_STRESS = PM4SandTensor(1.0, 1.0, 0.5, 0.0)
comptime _TO_STRAIN = PM4SandTensor(1.0, 1.0, 2.0, 0.0)


@fieldwise_init
struct PM4SandPoint(ImplicitlyCopyable, Movable):
    var stress: PM4SandTensor
    var alpha: PM4SandTensor
    var fabric: PM4SandTensor
    var elastic_strain: PM4SandTensor

    def __add__(self, other: Self) -> Self:
        return Self(
            self.stress + other.stress,
            self.alpha + other.alpha,
            self.fabric + other.fabric,
            self.elastic_strain + other.elastic_strain,
        )

    def scaled(self, factor: Float64) -> Self:
        return Self(
            self.stress * factor,
            self.alpha * factor,
            self.fabric * factor,
            self.elastic_strain * factor,
        )


@fieldwise_init
struct PM4SandIncrement(ImplicitlyCopyable, Movable):
    var point: PM4SandPoint
    var multiplier: Float64


@fieldwise_init
struct PM4SandDefinition(ImplicitlyCopyable, Movable):
    var flow: PM4SandFlowProperties
    var shear_coefficient: Float64
    var poisson: Float64
    var maximum_void_ratio: Float64
    var minimum_void_ratio: Float64
    var initial_relative_density: Float64
    var fabric_rate: Float64
    var modulus_degradation: Float64
    var sediment_pressure: Float64
    var sediment_minimum: Float64
    var scheme: Int
    var tangent_type: Int
    var tolerance: Float64
    var silt: Optional[PM4SiltProperties]
    var density_model: Optional[StressDensityParameters]


struct PM4SandState(ImplicitlyCopyable, Movable):
    var definition: PM4SandDefinition
    var committed: PM4SandPoint
    var trial: PM4SandPoint
    var history: PM4SandFlowHistory
    var committed_history: PM4SandFlowHistory
    var strain: PM4SandTensor
    var committed_strain: PM4SandTensor
    var offset: PM4SandTensor
    var reversal_min: PM4SandTensor
    var reversal_max: PM4SandTensor
    var committed_reversal_min: PM4SandTensor
    var committed_reversal_max: PM4SandTensor
    var virgin_reversal: Bool
    var reversal_pressure_product: Float64
    var initial_void_ratio: Float64
    var bulk: Float64
    var shear: Float64
    var tangent_bulk: Float64
    var tangent_shear: Float64
    var secondary_bulk: Float64
    var secondary_shear: Float64
    var bounding_ratio: Float64
    var dilation_ratio: Float64
    var multiplier: Float64
    var split_increment: Bool
    var post_shake: Bool
    var density_model: Optional[StressDensityState]

    def __init__(out self, definition: PM4SandDefinition):
        self.definition = definition
        self.committed = PM4SandPoint(_ZERO, _ZERO, _ZERO, _ZERO)
        self.trial = self.committed
        self.strain = _ZERO
        self.committed_strain = _ZERO
        self.offset = _ZERO
        var pmin = definition.flow.atmospheric_pressure / 200.0
        self.history = PM4SandFlowHistory(
            pmin,
            5.0 * pmin,
            0.0,
            definition.flow.fabric_limit / 100000.0,
            0.0,
            0.0,
            _ZERO,
            _ZERO,
            _ZERO,
            _ZERO,
        )
        self.committed_history = self.history
        self.reversal_min = _ZERO
        self.reversal_max = _ZERO
        self.committed_reversal_min = _ZERO
        self.committed_reversal_max = _ZERO
        self.virgin_reversal = True
        self.reversal_pressure_product = 0.0
        self.initial_void_ratio = (
            definition.maximum_void_ratio
            - (definition.maximum_void_ratio - definition.minimum_void_ratio)
            * definition.initial_relative_density
        )
        var elastic = pm4sand_elastic_moduli(
            _ZERO,
            True,
            definition.shear_coefficient,
            definition.flow.atmospheric_pressure,
            pmin,
            definition.poisson,
        )
        self.bulk = elastic[0]
        self.shear = elastic[1]
        self.tangent_bulk = self.bulk
        self.tangent_shear = self.shear
        self.secondary_bulk = self.bulk
        self.secondary_shear = self.shear
        self.bounding_ratio = 0.0
        self.dilation_ratio = 0.0
        self.multiplier = 0.0
        self.split_increment = False
        self.post_shake = False
        self.density_model = None
        if definition.density_model:
            self.density_model = StressDensityState(definition.density_model.value())

    def initialize_from_commit(mut self, elastic_stage: Bool):
        var original = self.committed.stress
        var raw_pressure = 0.5 * pm4sand_trace(original)
        var atmospheric = self.definition.flow.atmospheric_pressure
        var pressure: Float64
        var projection_min: Float64
        if self.definition.silt:
            projection_min = atmospheric / 200.0
            pressure = max(raw_pressure, projection_min)
            self._initialize_silt(original[1], pressure)
        else:
            self.history.pressure_min = max(raw_pressure / 200.0, atmospheric / 200.0)
            self.history.dilation_pressure_min = 10.0 * self.history.pressure_min
            pressure = max(raw_pressure, self.history.pressure_min)
            var ksi = pm4sand_state_parameter(
                self.definition.initial_relative_density,
                pressure,
                self.history.pressure_min,
                atmospheric,
                self.definition.flow.bolton_q,
                self.definition.flow.bolton_r,
            )
            if self.definition.flow.fabric_limit < 0.0:
                self.definition.flow.fabric_limit = min(0.7 * exp(-6.1 * ksi), 20.0)
            var nb = self.definition.flow.bounding_exponent
            var nd = self.definition.flow.dilation_exponent
            var mc = self.definition.flow.critical_ratio
            self.bounding_ratio = mc * exp(-nb * ksi if ksi < 0.0 else -nb / 4.0 * ksi)
            self.dilation_ratio = mc * exp(nd * ksi if ksi < 0.0 else nd * 4.0 * ksi)
            if self.definition.flow.dilation_scale < 0.0:
                if ksi >= 0.0:
                    self.definition.flow.dilation_scale = 1.24
                elif self.bounding_ratio > 2.0:
                    self.definition.flow.dilation_scale = 1.5
                else:
                    self.definition.flow.dilation_scale = (
                        2.5
                        * (asin(self.bounding_ratio / 2.0) - asin(mc / 2.0))
                        / (self.bounding_ratio - self.dilation_ratio)
                    )
            projection_min = self.history.pressure_min
        var initial = pm4sand_initialize_stress(
            original,
            projection_min,
            max(self.bounding_ratio, self.dilation_ratio),
            self.definition.flow.yield_ratio,
        )
        self.committed.stress = initial.stress
        self.offset = initial.offset
        self.committed.alpha = initial.backstress
        self.committed.fabric = _ZERO
        self.history.fabric_accumulated = 0.0
        self.history.fabric_peak = self.definition.flow.fabric_limit / 100000.0
        self.history.fabric_pressure = max(pressure, self.history.pressure_min) / 100.0
        self.history.apparent_reversal = initial.backstress if self.definition.silt else _ZERO
        self.history.previous_reversal = _ZERO
        self.history.true_reversal = initial.backstress
        self.history.fabric_at_reversal = _ZERO
        self.committed_reversal_min = initial.backstress
        self.committed_reversal_max = initial.backstress
        self.virgin_reversal = True
        self.reversal_pressure_product = 0.0
        self._update_moduli(initial.stress, elastic_stage)
        self._refresh_tangent()
        self._refresh_secondary_tangent()
        self.committed_history = self.history

    def _initialize_silt(mut self, vertical_stress: Float64, pressure: Float64):
        ref silt = self.definition.silt.value()
        ref flow = self.definition.flow
        var atmosphere = flow.atmospheric_pressure
        var mc = flow.critical_ratio
        if silt.strength_factor <= 0.0:
            silt.strength_factor = 1.0
        if silt.strength <= 0.0:
            silt.strength = silt.strength_ratio * vertical_stress
        else:
            silt.strength_ratio = silt.strength / vertical_stress
        silt.critical_pressure = 2.0 * silt.strength / mc
        var maximum_ratio = 2.0 * sin(60.0 / 180.0 * 3.14159265359)
        silt.bounding_constant = 1.0 / (pow(maximum_ratio / mc, 1.0 / flow.bounding_exponent) - 1.0)
        var minimum = min(pressure, silt.critical_pressure / 8.0)
        if silt.maximum_ru >= 0.0:
            silt.maximum_ru = min(0.99, silt.maximum_ru)
            minimum = (1.0 - silt.maximum_ru) * pressure / 2.0
        self.history.pressure_min = max(minimum, atmosphere / 200.0)
        if flow.fabric_limit < 0.0:
            flow.fabric_limit = min(20.0, max(10.0, 40.0 * silt.strength_ratio))
        if flow.fabric_dilation < 0.0:
            flow.fabric_dilation = min(1.3, 0.5 + 1.2 * max(silt.strength_ratio - 0.25, 0.0))
        silt.critical_void_ratio = self.initial_void_ratio + silt.compression_index * log(
            101.3 * 2.0 * silt.strength / mc / atmosphere
        )
        var ksi = silt.state_parameter(
            self.initial_void_ratio, max(pressure, self.history.pressure_min), atmosphere
        )
        var ratios = silt.surface_ratios(
            ksi, pressure, mc, flow.bounding_exponent, flow.dilation_exponent
        )
        self.bounding_ratio = ratios[0]
        self.dilation_ratio = ratios[1]

    def _update_moduli(mut self, stress: PM4SandTensor, elastic_stage: Bool):
        var atmospheric = self.definition.flow.atmospheric_pressure
        var pressure = max(0.5 * pm4sand_trace(stress), self.history.pressure_min)
        var q = 2.0 * sqrt(pow(0.5 * (stress[0] - stress[1]), 2.0) + pow(stress[2], 2.0))
        self.history.stress_ratio = q / pressure
        var shear = self.definition.shear_coefficient * atmospheric
        if not elastic_stage:
            var ratio_factor = 1.0 - 0.5 * min(
                1.0, pow(self.history.stress_ratio / self.bounding_ratio, 4.0)
            )
            var z = self.history.fabric_accumulated / self.definition.flow.fabric_limit
            var pressure_factor = sqrt(pressure / atmospheric)
            if self.definition.silt:
                pressure_factor = pow(
                    pressure / atmospheric, self.definition.silt.value().pressure_exponent
                )
            shear = (
                shear
                * pressure_factor
                * ratio_factor
                * (1.0 + z)
                / (1.0 + z * self.definition.modulus_degradation)
            )
            if self.post_shake and self.definition.silt:
                ref silt = self.definition.silt.value()
                var zcum = self.history.fabric_accumulated
                var shear_min = (
                    8.0
                    * pressure
                    / silt.compression_index
                    / (
                        1.0
                        + (silt.reconsolidation - 1.0)
                        * (zcum / (zcum + self.definition.flow.fabric_limit))
                    )
                )
                shear *= 1.0 - (1.0 - shear_min / shear) * pow(
                    max(1.0 - self.history.stress_ratio / self.dilation_ratio, 0.0), 0.25
                )
            elif self.post_shake:
                var zcum = self.history.fabric_accumulated
                var p_sed = (
                    self.definition.sediment_pressure
                    * (zcum / (zcum + self.definition.flow.fabric_limit))
                    * pow(max(1.0 - self.history.stress_ratio / self.dilation_ratio, 0.0), 0.25)
                )
                var minimum = self.definition.sediment_minimum
                shear *= min(
                    minimum
                    + (1.0 - minimum) * (0.5 * pm4sand_trace(stress) / 20.0 / (p_sed + 1e-10)),
                    1.0,
                )
        if self.definition.poisson == 0.5 or (
            self.definition.silt and self.definition.poisson > 0.5
        ):
            self.definition.poisson = 0.4999
        var nu = self.definition.poisson
        self.bulk = (2.0 / 3.0) * (1.0 + nu) / (1.0 - 2.0 * nu) * shear
        self.shear = shear

    def _refresh_tangent(mut self):
        self.tangent_bulk = self.bulk
        self.tangent_shear = self.shear

    def _refresh_secondary_tangent(mut self):
        self.secondary_bulk = self.tangent_bulk
        self.secondary_shear = self.tangent_shear

    def _relative_density(self, strain: PM4SandTensor) -> Float64:
        var emax = self.definition.maximum_void_ratio
        var void_ratio = self.initial_void_ratio - (1.0 + self.initial_void_ratio) * pm4sand_trace(
            strain
        )
        if self.definition.silt:
            return void_ratio
        return (emax - void_ratio) / (emax - self.definition.minimum_void_ratio)

    def _flow(mut self, point: PM4SandPoint, density: Float64, shear: Float64) -> PM4SandFlow:
        var flow = pm4sand_flow(
            self.definition.flow,
            self.history,
            point.stress,
            point.alpha,
            point.fabric,
            shear,
            density,
            self.definition.silt,
        )
        self.bounding_ratio = flow.bounding_ratio
        self.dilation_ratio = flow.dilation_ratio
        return flow

    def _increment(
        mut self,
        point: PM4SandPoint,
        strain: PM4SandTensor,
        density: Float64,
        pressure: Float64,
        neutral_strain: PM4SandTensor,
        stale_fabric: PM4SandTensor,
        fabric_alpha: PM4SandTensor,
        fabric_base: PM4SandTensor,
        bound_modulus: Bool = False,
        trial_backstress_increment: PM4SandTensor = _ZERO,
        trial_fabric_increment: PM4SandTensor = _ZERO,
    ) -> PM4SandIncrement:
        var flow = self._flow(point, density, self.shear)
        var ratio = pm4sand_deviator(point.stress) / pressure
        var nr = _dot(flow.normal, ratio)
        var denominator = flow.plastic_modulus + 2.0 * self.shear - self.bulk * flow.dilatancy * nr
        if bound_modulus and denominator < 0.0:
            var kp = -0.5 * (2.0 * self.shear - self.bulk * flow.dilatancy * nr)
            denominator = kp + 2.0 * self.shear - self.bulk * flow.dilatancy * nr
            flow.hardening = 1.5 * kp / (pressure * _dot(flow.bounding_distance, flow.normal))
        if abs(denominator) < 1e-10:
            return PM4SandIncrement(
                PM4SandPoint(_ZERO, _ZERO, _ZERO, neutral_strain), self.multiplier
            )

        var volume = pm4sand_trace(strain)
        var dev = (-volume / 3.0) * PM4SAND_IDENTITY + strain
        var mixed = flow.normal[0] * dev[0] + flow.normal[1] * dev[1] + flow.normal[2] * dev[2]
        var multiplier = (2.0 * self.shear * mixed - nr * self.bulk * volume) / denominator
        var stress = (dev * _TO_STRESS) * (2.0 * self.shear) + (
            self.bulk * volume
        ) * PM4SAND_IDENTITY
        if multiplier < 0.0:
            return PM4SandIncrement(PM4SandPoint(stress, _ZERO, _ZERO, _ZERO), multiplier)
        stress += (
            (self.bulk * flow.dilatancy) * PM4SAND_IDENTITY + flow.normal * (2.0 * self.shear)
        ) * -max(multiplier, 0.0)
        var fabric = stale_fabric
        var dilation_distance = flow.dilation_backstress - fabric_alpha - trial_backstress_increment
        if _dot(dilation_distance, flow.normal) < 0.0:
            var limit = self.definition.flow.fabric_limit
            var scale = (
                -self.definition.fabric_rate
                / (1.0 + max(self.history.fabric_accumulated / 2.0 / limit - 1.0, 0.0))
                * max(multiplier, 0.0)
            )
            fabric = (limit * flow.normal + fabric_base + trial_fabric_increment) * (
                scale if flow.dilatancy < 0.0 else 0.0
            )
        var alpha = flow.bounding_distance * ((2.0 / 3.0) * multiplier * flow.hardening)
        return PM4SandIncrement(
            PM4SandPoint(stress, alpha, fabric, multiplier * (_TO_STRAIN * flow.direction)),
            multiplier,
        )

    def _correct(
        mut self, point: PM4SandPoint, base_fabric: PM4SandTensor, density: Float64
    ) -> PM4SandPoint:
        var corrected = point
        var pmin = self.history.pressure_min
        var p = 0.5 * pm4sand_trace(point.stress)
        var m = self.definition.flow.yield_ratio
        var tolerance = self.definition.tolerance
        var residual = pm4sand_yield(point.stress, point.alpha, m)
        if p < pmin / 5.0:
            if residual < tolerance:
                corrected.stress += (pmin / 5.0 - p) * PM4SAND_IDENTITY
            else:
                var shear_ratio = 0.8 * self.definition.flow.critical_ratio
                corrected.stress = pmin / 5.0 * PM4SAND_IDENTITY
                corrected.stress[2] = shear_ratio * pmin / 5.0
                corrected.alpha = PM4SandTensor(0.0, 0.0, shear_ratio, 0.0)
            return corrected
        if residual < tolerance:
            return corrected

        var iterate = point
        var bulk = self.tangent_bulk if self.split_increment else self.bulk
        var shear = self.tangent_shear if self.split_increment else self.shear
        iterate.fabric = base_fabric
        for _ in range(25):
            var ratio = pm4sand_deviator(iterate.stress) / p
            var flow = self._flow(iterate, density, shear)
            var ds = pm4sand_elastic_stress_increment(
                self.multiplier * (flow.direction * _TO_STRAIN),
                bulk,
                shear,
            )
            var alpha_bar = (2.0 / 3.0 * flow.hardening) * flow.bounding_distance
            var df_ds = (-0.5 * _dot(flow.normal, ratio)) * PM4SAND_IDENTITY + flow.normal
            var df_da = flow.normal * -p
            var step = residual / (_dot(df_ds, ds) - _dot(df_da, alpha_bar))
            var stress = ds * -step + iterate.stress
            var alpha = alpha_bar * step + iterate.alpha
            if abs(pm4sand_yield(stress, alpha, m)) < abs(residual):
                iterate.stress -= ds * step
                iterate.alpha += alpha_bar * step
            else:
                step = residual / _dot(df_ds, df_ds)
                iterate.stress -= df_ds * step
            residual = pm4sand_yield(iterate.stress, iterate.alpha, m)
            if abs(residual) < tolerance:
                corrected.stress = iterate.stress
                corrected.alpha = iterate.alpha
                return corrected
            p = max(0.5 * pm4sand_trace(iterate.stress), pmin)

        # OpenSees performs the last search against the current trial object.
        # The trial stress and the stress passed into correction alias.
        return corrected

    def _modified_euler(
        mut self, original: PM4SandPoint, start: PM4SandTensor, end: PM4SandTensor
    ) -> PM4SandPoint:
        var strain = end - start
        var point = original
        point.elastic_strain += end
        point.elastic_strain -= start
        self._update_moduli(point.stress, False)
        var minimum_pressure = self.history.pressure_min / 5.0
        if 0.5 * pm4sand_trace(point.stress) < minimum_pressure:
            point.stress = pm4sand_deviator(point.stress) + minimum_pressure * PM4SAND_IDENTITY
        var position = 0.0
        var step = 1.0
        var min_step = 1e-4
        var tolerance = 1e-5
        var stale_fabric1 = _ZERO
        var stale_fabric2 = _ZERO
        while position < 1.0:
            var density = self._relative_density(strain * position + start)
            var delta = strain * step
            var first = self._increment(
                point,
                delta,
                density,
                0.5 * pm4sand_trace(point.stress),
                delta,
                stale_fabric1,
                point.alpha,
                point.fabric,
            )
            stale_fabric1 = first.point.fabric
            if not self.split_increment:
                self.multiplier = first.multiplier
            var predictor = point + first.point
            var predictor_pressure = 0.5 * pm4sand_trace(predictor.stress)
            if predictor_pressure < 0.0:
                if step == min_step:
                    return PM4SandPoint(
                        original.stress,
                        original.alpha,
                        original.fabric,
                        original.elastic_strain + strain,
                    )
                step = max(0.1 * step, min_step)
                continue
            var second = self._increment(
                predictor,
                delta,
                density,
                predictor_pressure,
                first.point.elastic_strain,
                stale_fabric2,
                point.alpha,
                point.fabric,
                trial_backstress_increment=first.point.alpha,
                trial_fabric_increment=first.point.fabric,
            )
            stale_fabric2 = second.point.fabric
            self.multiplier = second.multiplier
            var increment = (first.point + second.point).scaled(0.5)
            if 0.5 * pm4sand_trace(increment.stress + point.stress) < 0.0:
                if step == min_step:
                    return PM4SandPoint(
                        original.stress,
                        original.alpha,
                        original.fabric,
                        original.elastic_strain + strain,
                    )
                step = max(0.1 * step, min_step)
                continue
            var stress_norm = pm4sand_norm(point.stress)
            var error = pm4sand_norm(second.point.stress - first.point.stress)
            if stress_norm >= 0.5:
                error /= 2.0 * stress_norm
            if error > tolerance:
                if step == min_step:
                    point.stress += increment.stress
                    point.alpha += increment.alpha
                    point.elastic_strain -= increment.elastic_strain
                    point = self._correct(point, original.fabric, density)
                    position += step
                step = max(max(0.8 * sqrt(tolerance / error), 0.1) * step, min_step)
            else:
                point.stress += increment.stress
                point.alpha += increment.alpha
                point.fabric += increment.fabric
                point.elastic_strain -= increment.elastic_strain
                point = self._correct(point, original.fabric, density)
                position += step
                var q = max(0.8 * sqrt(tolerance / error), 0.5)
                step = min(max(q * step, min_step), 1.0 - position)
        return point

    def _forward_euler(
        mut self,
        original: PM4SandPoint,
        start: PM4SandTensor,
        end: PM4SandTensor,
        predicted_stress: PM4SandTensor,
    ) -> PM4SandPoint:
        var strain = end - start
        var pressure = max(0.5 * pm4sand_trace(original.stress), self.history.pressure_min)
        self._update_moduli(predicted_stress, False)
        var predictor = original
        predictor.stress = predicted_stress
        var increment = self._increment(
            predictor,
            strain,
            self._relative_density(start),
            pressure,
            strain,
            _ZERO,
            original.alpha,
            original.fabric,
        )
        self.multiplier = increment.multiplier
        var result = original + increment.point
        result.elastic_strain = original.elastic_strain + strain - increment.point.elastic_strain
        return self._correct(result, original.fabric, self._relative_density(end))

    def _runge_kutta(
        mut self,
        original: PM4SandPoint,
        start: PM4SandTensor,
        end: PM4SandTensor,
    ) -> PM4SandPoint:
        var point = original
        var strain = end - start
        var delta = strain * 0.5
        var neutral = delta + (2.0 / 3.0 * pm4sand_trace(delta)) * PM4SAND_IDENTITY
        point.elastic_strain += strain
        var minimum = self.history.pressure_min / 5.0
        if 0.5 * pm4sand_trace(point.stress) < minimum:
            point.stress = pm4sand_deviator(point.stress) + minimum * PM4SAND_IDENTITY
        var fabric1 = _ZERO
        var fabric2 = _ZERO
        var fabric3 = _ZERO
        var fabric4 = _ZERO
        for substep in range(2):
            var density = self._relative_density(start + (Float64(substep) * 0.5) * strain)
            var stage1 = self._increment(
                point,
                delta,
                density,
                0.5 * pm4sand_trace(point.stress),
                neutral,
                fabric1,
                original.alpha,
                original.fabric,
                Bool(self.definition.silt),
            )
            self.multiplier = stage1.multiplier
            var k1 = stage1.point
            fabric1 = k1.fabric
            var mid = point + k1.scaled(0.5)
            mid.alpha = original.alpha + k1.alpha * 0.5
            var stage2 = self._increment(
                mid,
                delta,
                density,
                0.5 * pm4sand_trace(mid.stress),
                neutral,
                fabric2,
                original.alpha,
                original.fabric + k1.fabric * 0.5,
            )
            self.multiplier = stage2.multiplier
            var k2 = stage2.point
            fabric2 = k2.fabric
            mid = point + k2.scaled(0.5)
            mid.alpha = original.alpha + k2.alpha * 0.5
            var stage3 = self._increment(
                mid,
                delta,
                density,
                0.5 * pm4sand_trace(mid.stress),
                neutral,
                fabric3,
                original.alpha,
                original.fabric + k2.fabric * 0.5,
            )
            self.multiplier = stage3.multiplier
            var k3 = stage3.point
            fabric3 = k3.fabric
            var last = point + k3
            last.alpha = original.alpha + k3.alpha
            var stage4 = self._increment(
                last,
                delta,
                density,
                0.5 * pm4sand_trace(last.stress),
                neutral,
                fabric4,
                original.alpha,
                original.fabric + k3.fabric,
            )
            self.multiplier = stage4.multiplier
            var k4 = stage4.point
            fabric4 = k4.fabric
            var increment = ((k1 + k4) + (k2 + k3).scaled(2.0)).scaled(1.0 / 6.0)
            point.stress += increment.stress
            point.alpha += increment.alpha
            point.fabric += increment.fabric
            point.elastic_strain -= increment.elastic_strain
            point = self._correct(point, original.fabric, density)
        return point

    def _intersection(self, increment: PM4SandTensor, unloading: Bool) -> Float64:
        var m = self.definition.flow.yield_ratio
        var tolerance = self.definition.tolerance
        var stress = self.committed.stress
        var alpha = self.committed.alpha
        var lower = 0.0
        var upper = 1.0
        if unloading:
            var start_residual = pm4sand_yield(stress, alpha, m)
            var low_residual = start_residual
            var found = False
            for _ in range(9):
                var step = (upper - lower) / 20.0
                for _ in range(19):
                    var a = lower + step
                    var residual = pm4sand_yield(increment * a + stress, alpha, m)
                    if residual > tolerance:
                        upper = a
                        if low_residual < -tolerance:
                            found = True
                        else:
                            lower = 0.0
                            low_residual = start_residual
                        break
                    lower = a
                    low_residual = residual
                    if found:
                        break

        var low = pm4sand_yield(stress + increment * lower, alpha, m)
        var high = pm4sand_yield(stress + increment * upper, alpha, m)
        for _ in range(10):
            var a = upper - high * (upper - lower) / (high - low)
            var residual = pm4sand_yield(stress + increment * a, alpha, m)
            if abs(residual) < tolerance:
                return min(1.0, max(0.0, 0.0 if a < 1e-10 else (1.0 if a > 1.0 - 1e-10 else a)))
            if residual * low < 0.0:
                upper = a
                high = residual
            else:
                high = high * low / (low + residual)
                lower = a
                low = residual
        return 0.0

    def set_trial(mut self, external_strain: PM4SandTensor, elastic_stage: Bool):
        self.strain = -external_strain
        if self.density_model:
            ref density = self.density_model.value()
            density.set_trial(external_strain)
            self.trial.stress = -density.trial_stress
            return
        self.trial = self.committed
        var strain = self.strain - self.committed_strain
        self.history.apparent_reversal = self.committed_history.apparent_reversal
        self.history.previous_reversal = self.committed_history.previous_reversal
        self.history.true_reversal = self.committed_history.true_reversal
        self.history.fabric_at_reversal = self.committed_history.fabric_at_reversal
        self.reversal_min = self.committed_reversal_min
        self.reversal_max = self.committed_reversal_max
        if elastic_stage:
            if not self.definition.silt:
                self._update_moduli(self.committed.stress, True)
            self._refresh_tangent()
            self._refresh_secondary_tangent()
            self.trial.stress += pm4sand_elastic_stress_increment(strain, self.bulk, self.shear)
            self.trial.elastic_strain += strain
            var pressure = 0.5 * pm4sand_trace(self.trial.stress)
            if pressure > self.history.pressure_min:
                self.trial.alpha = pm4sand_deviator(self.trial.stress) / pressure
            return

        var stress = self.committed.stress
        var alpha = self.committed.alpha
        var normal = pm4sand_yield_normal(
            stress
            + pm4sand_elastic_stress_increment(strain, self.tangent_bulk, self.tangent_shear),
            alpha,
        )
        if _dot(alpha - self.history.true_reversal, normal) < 0.0:
            self.history.previous_reversal = self.history.apparent_reversal
            self.history.true_reversal = alpha
            self.history.fabric_at_reversal = self.committed.fabric
            var pressure = max(0.5 * pm4sand_trace(stress), self.history.pressure_min)
            var zxp = pm4sand_norm(self.committed.fabric) * pressure
            if (
                zxp > self.reversal_pressure_product and pressure > self.history.fabric_pressure
            ) or self.virgin_reversal:
                self.history.fabric_pressure = pressure
                self.reversal_pressure_product = zxp
                self.virgin_reversal = False
            for i in range(3):
                if self.history.apparent_reversal[i] > 0.0:
                    self.reversal_min[i] = min(self.reversal_min[i], alpha[i])
                else:
                    self.reversal_max[i] = max(self.reversal_max[i], alpha[i])
            if alpha[2] * self.history.previous_reversal[2] > 0.0:
                for i in range(3):
                    self.history.apparent_reversal[i] = max(0.0, self.reversal_min[i]) if normal[
                        i
                    ] > 0.0 else min(0.0, self.reversal_max[i])
            else:
                self.history.apparent_reversal = alpha

        self._refresh_tangent()
        var volume = pm4sand_trace(strain)
        var dev = strain - (volume / 3.0) * PM4SAND_IDENTITY
        var predictor = (self.bulk * volume) * PM4SAND_IDENTITY + (_TO_STRESS * dev) * (
            2.0 * self.shear
        )
        var m = self.definition.flow.yield_ratio
        var tolerance = self.definition.tolerance
        self.trial.stress += predictor
        self.trial.elastic_strain += strain
        if pm4sand_yield(self.trial.stress, alpha, m) <= tolerance:
            self.multiplier = 0.0
            self._refresh_secondary_tangent()
            return
        var committed_yield = pm4sand_yield(stress, alpha, m)
        var fraction = 0.0
        var ce_strain = pm4sand_elastic_stress_increment(strain, self.bulk, self.shear)
        if committed_yield < -tolerance:
            fraction = self._intersection(ce_strain, False)
        elif abs(committed_yield) < tolerance:
            var norm = pm4sand_norm(predictor)
            if _dot(pm4sand_yield_normal(stress, alpha), predictor) / (
                1.0 if norm == 0.0 else norm
            ) <= -sqrt(tolerance):
                fraction = self._intersection(ce_strain, True)

        var point = self.committed
        var start = self.committed_strain + strain * fraction
        point.stress += pm4sand_elastic_stress_increment(strain * fraction, self.bulk, self.shear)
        point.elastic_strain += strain * fraction
        var step = self.strain - start
        var magnitude = max(abs(step[0]), max(abs(step[1]), abs(step[2])))
        var scheme = self.definition.scheme
        if scheme == 1:
            point = self._modified_euler(point, start, self.strain)
        elif scheme == 2:
            point = self._forward_euler(point, start, self.strain, self.trial.stress)
        elif scheme == 3:
            point = self._runge_kutta(point, start, self.strain)
        elif magnitude > 1e-5:
            var count = Int(floor(magnitude / 1e-5)) + 1
            step /= Float64(count)
            var old_bulk = self.bulk
            var old_shear = self.shear
            var predicted_stress = self.trial.stress
            self.split_increment = True
            for _ in range(count):
                var end = start + step
                if scheme == 4:
                    point = self._forward_euler(point, start, end, predicted_stress)
                    predicted_stress = point.stress
                else:
                    point = self._modified_euler(point, start, end)
                start = end
            self.bulk = old_bulk
            self.shear = old_shear
            self.split_increment = False
        elif scheme == 4:
            point = self._forward_euler(point, start, self.strain, self.trial.stress)
        else:
            point = self._modified_euler(point, start, self.strain)
        self.trial = point

    def commit(mut self, elastic_stage: Bool):
        if self.density_model:
            self.density_model.value().commit()
            self.committed = self.trial
            self.committed_strain = self.strain
            return
        self._update_moduli(self.trial.stress, elastic_stage)
        self._refresh_tangent()
        self._refresh_secondary_tangent()
        var current_ratio = self.history.stress_ratio
        if (
            current_ratio > self.bounding_ratio
            and not elastic_stage
            and (
                not self.definition.silt or abs(self.trial.stress[1] - self.trial.stress[0]) < 1e-5
            )
        ):
            var p = 0.5 * pm4sand_trace(self.trial.stress)
            var r = pm4sand_deviator(self.trial.stress) * (self.bounding_ratio / current_ratio / p)
            self.trial.stress = p * PM4SAND_IDENTITY + r * p
            self.trial.alpha = (
                r * (self.bounding_ratio - self.definition.flow.yield_ratio) / self.bounding_ratio
            )
        var diff = self.trial.fabric - self.committed.fabric
        self.history.fabric_accumulated += sqrt(_dot(diff, diff) / 2.0)
        self.history.fabric_peak = max(
            self.history.fabric_peak, sqrt(_dot(self.trial.fabric, self.trial.fabric) / 2.0)
        )
        self.committed = self.trial
        self.committed_strain = self.strain
        self.committed_history = self.history
        self.committed_reversal_min = self.reversal_min
        self.committed_reversal_max = self.reversal_max

    def stress(self) -> PM4SandTensor:
        return -(self.trial.stress + self.offset)


def pm4sand_definition(values: Array[Float64, 28]) -> PM4SandDefinition:
    var dr = values[0]
    var atmosphere = 101.3 if values[4] < 0.0 else values[4]
    var h0 = max(0.3, (0.25 + dr) / 2.0) if values[5] < 0.0 else values[5]
    var ce = values[13]
    if ce <= 0.0:
        if dr > 0.75:
            ce = 0.2
        elif dr < 0.55:
            ce = 0.5
        else:
            ce = 0.5 - (dr - 0.55) * 1.5
    var phi = 33.0 if values[14] < 0.0 else values[14]
    var cdr = 5.0 + 25.0 * (dr - 0.35) if values[17] < 0.0 else values[17]
    var ckaf = 5.0 + 220.0 * pow(dr - 0.26, 3.0) if values[18] < 0.0 else values[18]
    var flow = PM4SandFlowProperties(
        atmosphere,
        10.0 if values[19] < 0.0 else values[19],
        1.5 if values[20] < 0.0 else values[20],
        2.0 * sin(phi / 180.0 * 3.14159265359),
        0.5 if values[8] < 0.0 else values[8],
        0.1 if values[9] < 0.0 else values[9],
        0.01 if values[21] < 0.0 else values[21],
        values[11],
        h0,
        min(35.0, max(4.0, ckaf)),
        values[10],
        min(cdr, 10.0),
        ce,
        values[2],
    )
    return PM4SandDefinition(
        flow,
        values[1],
        0.3 if values[15] < 0.0 else values[15],
        0.8 if values[6] < 0.0 else values[6],
        0.5 if values[7] < 0.0 else values[7],
        dr,
        250.0 if values[12] < 0.0 else values[12],
        2.0 if values[16] < 0.0 else values[16],
        atmosphere / 5.0 if values[23] < 0.0 else values[23],
        min(0.99, 0.03 * exp(2.6 * dr) if values[22] < 0.0 else values[22]),
        Int(UInt8(Int(values[24]))),
        Int(UInt8(Int(values[25]))),
        values[26],
        None,
        None,
    )


def pm4sand_parameter(mut state: PM4SandState, name: String, value: Float64, elastic_stage: Bool):
    if state.density_model:
        ref density = state.density_model.value()
        if name == "updateMaterialStage" or name == "materialState":
            density.stage = Int(value)
        elif name == "poissonRatio":
            density.parameters.poisson = value
        return
    if name == "FirstCall":
        state.initialize_from_commit(elastic_stage)
    elif name == "IntegrationScheme":
        state.definition.scheme = Int(UInt8(Int(value)))
    elif name == "refShearModulus" or name == "ShearModulus":
        state.definition.shear_coefficient = value
    elif name == "poissonRatio":
        state.definition.poisson = value
    elif name == "voidRatio":
        var eps_v = pm4sand_trace(state.strain)
        state.initial_void_ratio = (value + eps_v) / (1.0 - eps_v)
    elif name == "PostShake":
        state.post_shake = True
        state._update_moduli(state.trial.stress, elastic_stage)
    elif name == "Su_factor" and state.definition.silt:
        state.definition.silt.value().strength_factor = value


def pm4silt_definition(values: Array[Float64, 29]) -> PM4SandDefinition:
    var atmosphere = values[6]
    var nu = values[7]
    if nu < 0.0:
        nu = 0.3
    elif nu >= 0.5:
        nu = 0.49
    var phi = 32.0 if values[12] < 0.0 else values[12]
    var flow = PM4SandFlowProperties(
        atmosphere,
        0.0,
        0.0,
        2.0 * sin(phi / 180.0 * 3.14159265359),
        0.5 if values[14] < 0.0 else values[14],
        0.3 if values[15] < 0.0 else values[15],
        0.01 if values[23] < 0.0 else values[23],
        values[18],
        0.5 if values[9] < 0.0 else values[9],
        4.0 if values[22] < 0.0 else values[22],
        0.8 if values[16] < 0.0 else values[16],
        3.0,
        values[20],
        values[3],
    )
    var silt = PM4SiltProperties(
        values[0],
        values[1],
        values[5],
        0.75 if values[8] < 0.0 else values[8],
        0.06 if values[11] < 0.0 else values[11],
        0.8 if values[13] < 0.0 else values[13],
        values[17],
        2.0 if values[24] < 0.0 else values[24],
        0.0,
        0.0,
        0.0,
    )
    return PM4SandDefinition(
        flow,
        values[2],
        nu,
        0.9 if values[10] < 0.0 else values[10],
        0.0,
        0.0,
        100.0 if values[19] < 0.0 else values[19],
        3.0 if values[21] < 0.0 else values[21],
        0.0,
        0.0,
        Int(UInt8(Int(values[25]))),
        Int(UInt8(Int(values[26]))),
        values[27],
        silt,
        None,
    )


def stress_density_definition(parameters: StressDensityParameters) -> PM4SandDefinition:
    # All constitutive operations for this material delegate to SDM-UC.
    var definition = pm4sand_definition(Array[Float64, 28](fill=0.0))
    definition.density_model = parameters
    return definition
