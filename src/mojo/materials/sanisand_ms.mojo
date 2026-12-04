from std.collections import Array
from std.math import abs, exp, pow, sqrt
from materials.multi_yield import SoilTangent
from materials.sand_tensors import (
    ManzariParameters,
    ManzariPoint,
    ManzariVector,
    SAniSandMemoryParameters,
    _Moduli,
    _ZERO,
    _IDENTITY,
    _COVARIANT,
    _CONTRAVARIANT,
    _THIRD,
    _TWO_THIRDS,
    _SMALL,
    _ROOT_TWO_THIRDS,
    _trace,
    _dev,
    _dot,
    _mixed,
    _norm,
    _symmetric_product,
    _matmul,
)


def sanisand_parameters(values: Array[Float64, 24]) -> ManzariParameters:
    return ManzariParameters(
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
        values[9],
        values[10],
        values[11],
        values[12],
        values[13],
        values[14],
        0.0,
        0.0,
        Int(UInt8(Int(values[19]))),
        Int(UInt8(Int(values[20]))),
        Int(UInt8(Int(values[21]))),
        values[22],
        values[23],
        SAniSandMemoryParameters(values[15], values[16], values[17]),
        None,
    )


def sanisand_moduli(
    params: ManzariParameters, stress: ManzariVector, void_ratio: Float64, elastic: Bool
) -> _Moduli:
    var patm = params.atmospheric_pressure
    var pressure = max(_THIRD * _trace(stress), params.pressure_min())
    var shear = params.shear_coefficient * patm * pow(2.97 - void_ratio, 2.0) / (1.0 + void_ratio)
    if not elastic:
        shear *= sqrt(pressure / patm)
    return _Moduli(
        _TWO_THIRDS * (1.0 + params.poisson) / (1.0 - 2.0 * params.poisson) * shear, shear
    )


def sanisand_yield(
    params: ManzariParameters, stress: ManzariVector, alpha: ManzariVector
) -> Float64:
    var pressure = _THIRD * _trace(stress)
    return _norm(_dev(stress) - pressure * alpha) - _ROOT_TWO_THIRDS * params.yield_ratio * pressure


def sanisand_normal(
    params: ManzariParameters, stress: ManzariVector, alpha: ManzariVector
) -> ManzariVector:
    var pressure = _THIRD * _trace(stress)
    if abs(pressure) < params.pressure_min():
        return _ZERO
    var shifted = _dev(stress) - pressure * alpha
    return shifted / max(_norm(shifted), _SMALL)


def _void_ratio(params: ManzariParameters, strain: ManzariVector) -> Float64:
    return params.initial_void_ratio - (1.0 + params.initial_void_ratio) * _trace(strain)


def sanisand_intersection(
    params: ManzariParameters,
    base: ManzariPoint,
    start: ManzariVector,
    change: ManzariVector,
    unloading: Bool,
) -> Float64:
    var low = 0.0
    var high = 1.0
    var tolerance = params.yield_tolerance
    if unloading:
        var unloading_stress = sanisand_moduli(
            params, base.sigma, _void_ratio(params, start), False
        ).stress(change)
        for _ in range(19):
            var middle = high - (high - low) / 2.0
            var residual = sanisand_yield(
                params, base.sigma + middle * unloading_stress, base.alpha
            )
            if residual > tolerance:
                high = middle
            elif residual < -tolerance:
                low = middle
                break
            else:
                return middle
    var low_stress = sanisand_moduli(
        params, base.sigma, _void_ratio(params, start + low * change), False
    ).stress(change)
    var high_stress = sanisand_moduli(
        params, base.sigma, _void_ratio(params, start + high * change), False
    ).stress(change)
    var fl = sanisand_yield(params, base.sigma + low * low_stress, base.alpha)
    var fh = sanisand_yield(params, base.sigma + high * high_stress, base.alpha)
    for _ in range(10):
        var a = high - fh * (high - low) / (fh - fl)
        var f = sanisand_yield(params, base.sigma + a * high_stress, base.alpha)
        if abs(f) < tolerance:
            if a > 1.0 - _SMALL:
                return 1.0
            return 0.0 if a < _SMALL else a
        if f * fl < 0.0:
            high = a
            fh = f
        else:
            fh = fh * fl / (fl + f)
            low = a
            fl = f
    return 0.0


@fieldwise_init
struct SAniSandIncrement(ImplicitlyCopyable, Movable):
    var stress: ManzariVector
    var alpha: ManzariVector
    var center: ManzariVector
    var plastic_strain: ManzariVector
    var expansion: Float64
    var contraction: Float64

    def __add__(self, other: Self) -> Self:
        return Self(
            self.stress + other.stress,
            self.alpha + other.alpha,
            self.center + other.center,
            self.plastic_strain + other.plastic_strain,
            self.expansion + other.expansion,
            self.contraction + other.contraction,
        )

    def __sub__(self, other: Self) -> Self:
        return Self(
            self.stress - other.stress,
            self.alpha - other.alpha,
            self.center - other.center,
            self.plastic_strain - other.plastic_strain,
            self.expansion - other.expansion,
            self.contraction - other.contraction,
        )

    def scaled(self, scale: Float64) -> Self:
        return Self(
            scale * self.stress,
            scale * self.alpha,
            scale * self.center,
            scale * self.plastic_strain,
            scale * self.expansion,
            scale * self.contraction,
        )

    def divided(self, divisor: Float64) -> Self:
        return Self(
            self.stress / divisor,
            self.alpha / divisor,
            self.center / divisor,
            self.plastic_strain / divisor,
            self.expansion / divisor,
            self.contraction / divisor,
        )


@fieldwise_init
struct SAniSandState(ImplicitlyCopyable, Movable):
    var stress: ManzariVector
    var alpha: ManzariVector
    var center: ManzariVector
    var elastic_strain: ManzariVector
    var expansion: Float64
    var contraction: Float64

    def apply(self, increment: SAniSandIncrement) -> Self:
        return Self(
            self.stress + increment.stress,
            self.alpha + increment.alpha,
            self.center + increment.center,
            self.elastic_strain - increment.plastic_strain,
            self.expansion + increment.expansion,
            self.contraction + increment.contraction,
        )


@fieldwise_init
struct _Rate(ImplicitlyCopyable, Movable):
    var change: SAniSandIncrement
    var tangent: SoilTangent
    var moduli: _Moduli
    var multiplier: Float64


def _stage(
    params: ManzariParameters,
    memory: SAniSandMemoryParameters,
    point: SAniSandState,
    reversal: ManzariVector,
    void_ratio: Float64,
    volume: Float64,
    dev: ManzariVector,
) -> _Rate:
    var stress = point.stress
    var p = _THIRD * _trace(stress)
    if p < params.pressure_min():
        stress = _dev(stress) + params.pressure_min() * _IDENTITY
        p = _THIRD * _trace(stress)
    var stress_ratio = _dev(stress) / p
    var n = sanisand_normal(params, stress, point.alpha)
    var nn = _symmetric_product(n, n)
    var nnn = _trace(_symmetric_product(n, nn))
    var cos3 = min(1.0, max(-1.0, sqrt(6.0) * nnn))
    var c = params.compression_extension_ratio
    var g = 2.0 * c / ((1.0 + c) - (1.0 - c) * cos3)
    var g_reverse = 2.0 * c / ((1.0 + c) + (1.0 - c) * cos3)
    var pn = p / params.atmospheric_pressure
    var psi = void_ratio - (
        params.critical_void_ratio
        - params.critical_line_slope * pow(pn, params.critical_line_exponent)
    )
    var m = params.yield_ratio
    var bounding_scale = params.critical_ratio * exp(-params.bounding_exponent * psi)
    var ab = _ROOT_TWO_THIRDS * (g * bounding_scale - m) * n
    var ab_reverse = -_ROOT_TWO_THIRDS * (g_reverse * bounding_scale - m) * n
    var dilation_scale = params.critical_ratio * exp(params.dilation_exponent * psi)
    var ad = _ROOT_TWO_THIRDS * (g * dilation_scale - m) * n
    var ad_reverse = _ROOT_TWO_THIRDS * (g_reverse * dilation_scale - m) * (-n)
    var b0 = (
        params.shear_coefficient
        * params.hardening
        * (1.0 - params.hardening_void_ratio * void_ratio)
        / sqrt(pn)
    )
    var b = ab - point.alpha
    var mm = max(0.01, point.expansion + point.contraction)
    var alpha_image = point.center + _ROOT_TWO_THIRDS * (mm - m) * n
    var memory_reverse = point.center - _ROOT_TWO_THIRDS * mm * n
    var memory_image = point.center + _ROOT_TWO_THIRDS * mm * n
    var distance = _dot(alpha_image - point.alpha, n)
    var reverse_distance = _dot(point.alpha - (point.center - _ROOT_TWO_THIRDS * (mm - m) * n), n)
    if distance < 0.0:
        alpha_image = point.alpha
        memory_image = stress_ratio
        distance = 0.0
    var r_reverse = point.alpha - _ROOT_TWO_THIRDS * m * n
    if reverse_distance < 0.0:
        memory_reverse = r_reverse
        distance = 2.0 * _ROOT_TWO_THIRDS * (mm - m)
    var x2 = _dot(n, r_reverse - memory_reverse)
    var shrink_fraction = 0.0 if x2 < 0.0 else x2 / _dot(n, memory_image - memory_reverse)
    if shrink_fraction < 0.0:
        shrink_fraction = 0.0
    if shrink_fraction > 1.0:
        shrink_fraction = 1.0
    var breference = max(2.0 * _ROOT_TWO_THIRDS * m, _dot(ab - ab_reverse, n))
    var dreference = max(2.0 * _ROOT_TWO_THIRDS * m, _norm(reversal))
    var dilation = (
        params.dilatancy
        * exp(memory.cyclic_dilatancy * max(_dot(ad_reverse - reversal, n), 0.0) / dreference)
        * _dot(ad - point.alpha, n)
    )
    if p < 0.001 * params.atmospheric_pressure:
        dilation *= 1.0 / (1.0 + exp(7.6349 - 7.2713 * p))
    var bb = 1.0 + 1.5 * (1.0 - c) / c * g * cos3
    var cc = 3.0 * sqrt(1.5) * (1.0 - c) / c * g
    var direction = bb * n - cc * (nn - _THIRD * _IDENTITY) + _THIRD * dilation * _IDENTITY
    var shrinkage = mm / memory.shrinkage * shrink_fraction
    var bm = ab - alpha_image
    var hardening_memory = min(
        1.0e10,
        0.5 * b0 / max(_dot(alpha_image - reversal, n), 1e-7)
        + 0.5 / _ROOT_TWO_THIRDS * shrinkage * max(-dilation, 0.0) / _dot(bm, n),
    )
    var hardening = min(
        1.0e7,
        b0
        / max(_dot(point.alpha - reversal, n), _SMALL)
        * exp(memory.cyclic_hardening * pow(pn, 0.5) * pow(distance / breference, 2.0)),
    )
    var elasticity = sanisand_moduli(params, stress, void_ratio, False)
    var g_el = elasticity.shear
    var k_el = elasticity.bulk
    var kp = _TWO_THIRDS * p * hardening * _dot(b, n)
    var nr = _dot(n, stress_ratio)
    var denominator = kp + 2.0 * g_el * (bb - cc * nnn) - k_el * dilation * nr
    if abs(denominator) < _SMALL:
        denominator = _SMALL
    var multiplier = (2.0 * g_el * _mixed(n, dev) - k_el * volume * nr) / denominator
    var positive = multiplier if multiplier > 0.0 else 0.0
    var normal_stress = (2.0 * g_el) * (bb * n - cc * (nn - _THIRD * _IDENTITY)) + (
        k_el * dilation
    ) * _IDENTITY
    var stress_change = (
        (2.0 * g_el) * (_CONTRAVARIANT * dev)
        + (k_el * volume) * _IDENTITY
        - (positive * normal_stress)
    )
    var alpha_change = positive * _TWO_THIRDS * hardening * b
    var center_change = positive * _TWO_THIRDS * hardening_memory * bm
    var plastic_strain = multiplier * (_COVARIANT * direction)
    var tangent = elasticity.tangent()
    if params.tangent_type > 1 and multiplier > 0.0:
        # The upstream tangent converts the flow direction twice.
        var covariant = _COVARIANT * direction
        var temp1 = elasticity.stress(_COVARIANT * covariant)
        var temp2 = elasticity.stress(_COVARIANT * (n - _THIRD * nr * _IDENTITY))
        var temp3 = _dot(temp2, covariant) + kp
        if abs(temp3) >= _SMALL:
            for i in range(6):
                for j in range(6):
                    tangent[6 * i + j] -= (1.0 / temp3) * (temp1[i] * temp2[j])
    return _Rate(
        SAniSandIncrement(
            stress_change,
            alpha_change,
            center_change,
            plastic_strain,
            1.0 / _ROOT_TWO_THIRDS * _dot(center_change, n),
            -shrinkage * max(-_trace(plastic_strain), 0.0),
        ),
        tangent,
        elasticity,
        multiplier,
    )


@fieldwise_init
struct SAniSandResult(ImplicitlyCopyable, Movable):
    var point: SAniSandState
    var initial: _Moduli
    var moduli: _Moduli
    var tangent: SoilTangent
    var multiplier: Float64


def sanisand_integrate(
    params: ManzariParameters,
    original: SAniSandState,
    reversal: ManzariVector,
    start: ManzariVector,
    end: ManzariVector,
) -> SAniSandResult:
    var change = end - start
    var initial = sanisand_moduli(params, original.stress, _void_ratio(params, start), False)
    var moduli = initial
    var memory = params.memory.value()
    var point = original
    point.elastic_strain += change
    if _THIRD * _trace(point.stress) < params.pressure_min():
        point.stress = _dev(point.stress) + params.pressure_min() * _IDENTITY
    var position = 0.0
    var step = 1.0
    var minimum = 1e-3
    var tolerance = params.residual_tolerance
    var consistent = SoilTangent(fill=0.0)
    var multiplier = 0.0
    while position < 1.0:
        var volume = step * _trace(change)
        var dev = step * _dev(change)
        var first = _stage(
            params,
            memory,
            point,
            reversal,
            _void_ratio(params, end + position * change),
            volume,
            dev,
        )
        var p2 = first.change.scaled(0.5)
        var second = _stage(
            params,
            memory,
            point.apply(p2),
            reversal,
            _void_ratio(params, end + p2.plastic_strain),
            volume,
            dev,
        )
        var p3 = (first.change + second.change).scaled(0.25)
        var third = _stage(
            params,
            memory,
            point.apply(p3),
            reversal,
            _void_ratio(params, end + p3.plastic_strain),
            volume,
            dev,
        )
        var p4 = third.change.scaled(2.0) - second.change
        var fourth = _stage(
            params,
            memory,
            point.apply(p4),
            reversal,
            _void_ratio(params, end + p4.plastic_strain),
            volume,
            dev,
        )
        var p5 = (first.change.scaled(7.0) + second.change.scaled(10.0) + fourth.change).divided(
            27.0
        )
        var fifth = _stage(
            params,
            memory,
            point.apply(p5),
            reversal,
            _void_ratio(params, end + p5.plastic_strain),
            volume,
            dev,
        )
        var p6 = (
            first.change.scaled(28.0)
            - second.change.scaled(125.0)
            + third.change.scaled(546.0)
            + fourth.change.scaled(54.0)
            - fifth.change.scaled(378.0)
        ).divided(625.0)
        var sixth = _stage(
            params,
            memory,
            point.apply(p6),
            reversal,
            _void_ratio(params, end + p6.plastic_strain),
            volume,
            dev,
        )
        moduli = sixth.moduli
        multiplier = sixth.multiplier

        var increment = (first.change + third.change.scaled(4.0) + fourth.change).divided(6.0)
        var next = point.apply(increment)
        var n = sanisand_normal(params, next.stress, next.alpha)
        var yield_ratio = params.yield_ratio
        if next.expansion + next.contraction < yield_ratio:
            next.contraction = yield_ratio - next.expansion
        var radius = _ROOT_TWO_THIRDS * (next.expansion + next.contraction - yield_ratio)
        if _dot(next.center + radius * n - next.alpha, n) < -1e-4:
            next.center = next.alpha - radius * n
        var reverse_gap = _dot(next.alpha - (next.center - radius * n), n)
        if reverse_gap < -1e-4:
            next.expansion += abs(reverse_gap) / _ROOT_TWO_THIRDS

        if _THIRD * _trace(next.stress) < 0.0:
            if step == minimum:
                break
            step = max(0.1 * step, minimum)
            continue

        var difference = (
            first.change.scaled(-42.0)
            - third.change.scaled(224.0)
            - fourth.change.scaled(21.0)
            + fifth.change.scaled(162.0)
            + sixth.change.scaled(125.0)
        )
        var stress_norm = _norm(point.stress)
        var alpha_norm = _norm(point.alpha)
        var stress_error = _norm(difference.stress) / 336.0
        var alpha_error = _norm(difference.alpha) / 336.0
        if stress_norm >= 0.5:
            stress_error /= 2.0 * stress_norm
        if alpha_norm >= 0.5:
            alpha_error /= 2.0 * alpha_norm
        var error = max(stress_error, alpha_error)
        var factor = 0.8 * pow(tolerance / error, 0.2)
        if error > tolerance:
            if step == minimum:
                next.center = next.alpha
                next.expansion = original.expansion
                next.contraction = yield_ratio - original.expansion
                point = next
                position += step
            step = max(max(factor, 0.1) * step, minimum)
        else:
            point = next
            if params.tangent_type > 1:
                var tangent = SoilTangent(fill=0.0)
                var map = SoilTangent(fill=0.0)
                for j in range(6):
                    var column = _ZERO
                    for i in range(6):
                        column[i] = consistent[6 * i + j]
                    var scaled = initial.compliance(column)
                    for i in range(6):
                        map[6 * i + j] = scaled[i]
                        tangent[6 * i + j] = (
                            first.tangent[6 * i + j]
                            + 4.0 * third.tangent[6 * i + j]
                            + fourth.tangent[6 * i + j]
                        ) / 6.0
                    map[7 * j] += position
                consistent = _matmul(tangent, map)
            position += step
            step = min(max(min(factor, 2.0) * step, minimum), 1.0 - position)
    return SAniSandResult(point, initial, moduli, consistent, multiplier)
