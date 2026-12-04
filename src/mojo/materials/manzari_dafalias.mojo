from std.collections import Array
from std.math import abs, exp, pow, sqrt
from std.os import abort

from materials.multi_yield import SoilTangent
from materials.sanisand_ms import (
    SAniSandState,
    sanisand_moduli,
    sanisand_yield,
    sanisand_normal,
    sanisand_integrate,
    sanisand_intersection,
)

from materials.sand_tensors import (
    ManzariParameters,
    ManzariPoint,
    ManzariVector,
    manzari_parameters,
    _ZERO,
    _IDENTITY,
    _CONTRAVARIANT,
    _COVARIANT,
    _ROOT_TWO_THIRDS,
    _THIRD,
    _TWO_THIRDS,
    _SMALL,
    _trace,
    _dev,
    _dot,
    _mixed,
    _norm,
    _symmetric_product,
    _Moduli,
    _matmul,
)


@fieldwise_init
struct _Flow(ImplicitlyCopyable, Movable):
    var normal: ManzariVector
    var bounding: ManzariVector
    var direction: ManzariVector
    var deviatoric_direction: ManzariVector
    var dilatancy: Float64
    var hardening: Float64
    var b: Float64
    var c: Float64
    var normal_cube_trace: Float64
    var psi: Float64
    var cos3: Float64
    var shape: Float64
    var dilation_radius: Float64
    var bounding_radius: Float64
    var hardening_scale: Float64
    var dilation_scale: Float64


def _yield(stress: ManzariVector, alpha: ManzariVector, params: ManzariParameters) -> Float64:
    var pressure = _THIRD * _trace(stress) + params.residual_pressure()
    return _norm(_dev(stress) - pressure * alpha) - _ROOT_TWO_THIRDS * params.yield_ratio * pressure


def _normal(stress: ManzariVector, alpha: ManzariVector, pressure: Float64) -> ManzariVector:
    if abs(pressure) < _SMALL:
        return _ZERO
    var delta = alpha * -pressure + _dev(stress)
    var magnitude = _norm(delta)
    return delta / (1.0 if magnitude < _SMALL else magnitude)


def _flow(
    point: ManzariPoint, reversal: ManzariVector, e: Float64, params: ManzariParameters
) -> _Flow:
    var pressure = _THIRD * _trace(point.sigma) + params.residual_pressure()
    var p = max(pressure, _SMALL)
    var normal = _normal(point.sigma, point.alpha, pressure)
    var distance = _dot(point.alpha - reversal, normal)
    var psi = e - (
        params.critical_void_ratio
        - params.critical_line_slope
        * pow(p / params.atmospheric_pressure, params.critical_line_exponent)
    )
    var square = _symmetric_product(normal, normal)
    var cube_trace = _trace(_symmetric_product(normal, square))
    var cos3 = min(1.0, max(-1.0, sqrt(6.0) * cube_trace))
    var ratio = params.compression_extension_ratio
    var shape = 2.0 * ratio / ((1.0 + ratio) - (1.0 - ratio) * cos3)
    var bound = (
        shape * params.critical_ratio * exp(-params.bounding_exponent * psi) - params.yield_ratio
    )
    var dilation = (
        shape * params.critical_ratio * exp(params.dilation_exponent * psi) - params.yield_ratio
    )
    var hardening_scale = (
        params.shear_coefficient
        * params.hardening
        * (1.0 - params.hardening_void_ratio * e)
        / sqrt(p / params.atmospheric_pressure)
    )
    var hardening = 1e10 if abs(distance) < _SMALL else hardening_scale / distance
    var bounding = normal * (_ROOT_TWO_THIRDS * bound) - point.alpha
    var dilative_distance = normal * (_ROOT_TWO_THIRDS * dilation) - point.alpha
    var dilation_scale = params.dilatancy * (1.0 + max(_dot(point.fabric, normal), 0.0))
    var dilatancy = dilation_scale * _dot(dilative_distance, normal)
    if p < 0.05 * params.atmospheric_pressure:
        dilatancy *= 1.0 / (1.0 + exp(7.6349 - 7.2713 * p))
    var b = 1.0 + 1.5 * (1.0 - ratio) / ratio * shape * cos3
    var c = 3.0 * sqrt(1.5) * (1.0 - ratio) / ratio * shape
    var dev_direction = normal * b - (square - _THIRD * _IDENTITY) * c
    return _Flow(
        normal,
        bounding,
        dev_direction + (_THIRD * dilatancy) * _IDENTITY,
        dev_direction,
        dilatancy,
        hardening,
        b,
        c,
        cube_trace,
        psi,
        cos3,
        shape,
        dilation,
        bound,
        hardening_scale,
        dilation_scale,
    )


def _moduli(stress: ManzariVector, params: ManzariParameters, elastic: Bool) -> _Moduli:
    var pressure = max(_THIRD * _trace(stress), params.pressure_min())
    var e = params.initial_void_ratio
    var shear = (
        params.shear_coefficient * params.atmospheric_pressure * pow(2.97 - e, 2.0) / (1.0 + e)
    )
    if not elastic:
        shear *= sqrt(pressure / params.atmospheric_pressure)
    return _Moduli(
        _TWO_THIRDS * (1.0 + params.poisson) / (1.0 - 2.0 * params.poisson) * shear, shear
    )


def _elastic_plastic_tangent(
    stress: ManzariVector, gamma: Float64, moduli: _Moduli, flow: _Flow, residual: Float64
) -> SoilTangent:
    var tangent = moduli.tangent()
    if gamma <= 0.0:
        return tangent
    var pressure = max(_THIRD * _trace(stress) + residual, _SMALL + residual)
    var nr = _dot(flow.normal, _dev(stress) / pressure)
    var kp = _TWO_THIRDS * pressure * flow.hardening * _dot(flow.bounding, flow.normal)
    var r = flow.direction * _COVARIANT
    var left = moduli.stress(r * _COVARIANT)
    var right = moduli.stress((flow.normal - (_THIRD * nr) * _IDENTITY) * _COVARIANT)
    var denominator = _dot(right, r) + kp
    if abs(denominator) < _SMALL:
        return tangent
    var factor = -1.0 / denominator
    for i in range(6):
        for j in range(6):
            tangent[6 * i + j] += (left[i] * right[j]) * factor
    return tangent


@fieldwise_init
struct _Increment(ImplicitlyCopyable, Movable):
    var point: ManzariPoint
    var gamma: Float64
    var flow: _Flow

    def applied(self, point: ManzariPoint) -> ManzariPoint:
        return ManzariPoint(
            point.sigma + self.point.sigma,
            point.alpha + self.point.alpha,
            point.fabric + self.point.fabric,
            point.elastic_strain,
        )


@fieldwise_init
struct _RambergOsgoodHistory(ImplicitlyCopyable, Movable):
    var reversal_stress: ManzariVector
    var reversal_strain: ManzariVector
    var reference_ratio: Float64
    var strain_increment: Float64
    var first_shear: Bool

    def shear_strain(self, strain: ManzariVector) -> Float64:
        return sqrt(0.5) * _norm((_dev(strain) - self.reversal_strain) * _CONTRAVARIANT)


struct ManzariState(ImplicitlyCopyable, Movable):
    var params: ManzariParameters
    var committed: ManzariPoint
    var trial: ManzariPoint
    var strain: ManzariVector
    var committed_strain: ManzariVector
    var reversal: ManzariVector
    var committed_reversal: ManzariVector
    var moduli: _Moduli
    var ce: SoilTangent
    var cep: SoilTangent
    var consistent: SoilTangent
    var gamma: Float64
    var void_ratio: Float64
    var correct_stress: Bool
    var memory_radius: Tuple[Float64, Float64]
    var committed_memory_radius: Tuple[Float64, Float64]
    var ramberg_osgood: Optional[_RambergOsgoodHistory]

    def __init__(out self, params: ManzariParameters):
        self.params = params
        self.committed = ManzariPoint(_ZERO, _ZERO, _ZERO, _ZERO)
        if params.memory or params.ramberg_osgood:
            self.committed.sigma = params.pressure_min() * _IDENTITY
        self.trial = self.committed
        self.strain = _ZERO
        self.committed_strain = _ZERO
        self.reversal = _ZERO
        self.committed_reversal = _ZERO
        self.moduli = _moduli(params.atmospheric_pressure * _IDENTITY, params, False)
        self.ce = self.moduli.tangent()
        self.cep = self.ce
        self.consistent = self.ce
        self.gamma = 0.0
        self.void_ratio = params.initial_void_ratio
        self.correct_stress = True
        self.memory_radius = (params.yield_ratio, 0.0)
        self.committed_memory_radius = self.memory_radius
        self.ramberg_osgood = None
        if params.ramberg_osgood:
            ref ro = params.ramberg_osgood.value()
            var pressure = params.pressure_min()
            var peak = ro.maximum_shear(pressure, params.atmospheric_pressure, self.void_ratio)
            self.ramberg_osgood = _RambergOsgoodHistory(
                self.committed.sigma,
                _ZERO,
                ro.modulus_ratio * peak * ro.reference_strain / pressure,
                0.0,
                True,
            )
            self.moduli = self._elastic_moduli(self.committed.sigma, self.void_ratio, False)
            self.ce = self.moduli.tangent()
            self.cep = self.ce
            self.consistent = self.ce

    def _void_ratio(self, strain: ManzariVector) -> Float64:
        return self.params.initial_void_ratio - (1.0 + self.params.initial_void_ratio) * _trace(
            strain
        )

    def _pressure(self, stress: ManzariVector) -> Float64:
        return _THIRD * _trace(stress) + self.params.residual_pressure()

    def _elastic_moduli(self, stress: ManzariVector, void_ratio: Float64, elastic: Bool) -> _Moduli:
        if not self.ramberg_osgood:
            return _moduli(stress, self.params, elastic)
        ref history = self.ramberg_osgood.value()
        ref ro = self.params.ramberg_osgood.value()
        var minimum = self.params.pressure_min()
        var pressure = max(_THIRD * _trace(stress), minimum)
        var shear = ro.maximum_shear(pressure, self.params.atmospheric_pressure, void_ratio)
        if not elastic:
            var reversal = max(_THIRD * _trace(history.reversal_stress), minimum)
            var ratio = sqrt(0.5) * _norm(
                _dev(stress) / pressure - _dev(history.reversal_stress) / reversal
            )
            var amplitude = history.reference_ratio if history.first_shear else (
                2.0 * history.reference_ratio
            )
            var limit = ro.exponent * (1.0 / ro.modulus_ratio - 1.0)
            var factor = 1.0 + limit * pow(ratio / amplitude, ro.exponent - 1.0)
            factor = factor if factor < 1.0 + limit else 1.0 + limit
            shear /= max(factor, 1.0)
        var nu = self.params.poisson
        return _Moduli(_TWO_THIRDS * (1.0 + nu) / (1.0 - 2.0 * nu) * shear, shear)

    def _update_ramberg_osgood_reversal(mut self, elastic: Bool):
        ref history = self.ramberg_osgood.value()
        ref ro = self.params.ramberg_osgood.value()
        var strain_change = history.shear_strain(self.strain) - history.shear_strain(
            self.committed_strain
        )
        var reversal = strain_change * history.strain_increment < -1.0e-14
        var consolidation = history.first_shear and abs(strain_change) < 1.0e-10
        if consolidation or reversal:
            var pressure = _THIRD * _trace(self.committed.sigma)
            var peak = ro.maximum_shear(pressure, self.params.atmospheric_pressure, self.void_ratio)
            history.reference_ratio = ro.modulus_ratio * peak * ro.reference_strain / pressure
        if reversal and not consolidation:
            history.reversal_stress = self.committed.sigma
            history.reversal_strain = _dev(self.committed_strain)
            history.first_shear = elastic
            self.moduli = self._elastic_moduli(self.committed.sigma, self.void_ratio, elastic)

    def elastic_to_plastic(mut self):
        if self.params.memory:
            return
        var minimum = self.params.pressure_min()
        if _trace(self.trial.sigma) < 3.0 * minimum or _trace(self.committed.sigma) < 3.0 * minimum:
            self.trial.sigma = minimum * _IDENTITY
            self.committed.sigma = self.trial.sigma
            self.trial.alpha = _ZERO
            self.committed.alpha = _ZERO
            return
        var ratio = sqrt(1.5) * _norm(_dev(self.trial.sigma)) / self._pressure(self.trial.sigma)
        if ratio > self.params.critical_ratio:
            self.params.critical_ratio = 1.1 * ratio

    def tangent(self, initial: Bool = False) -> SoilTangent:
        if initial or self.params.tangent_type == 0:
            return self.ce
        if self.params.tangent_type == 1:
            return self.cep
        return self.consistent

    def commit(mut self, elastic: Bool):
        if self.ramberg_osgood:
            ref history = self.ramberg_osgood.value()
            history.strain_increment = history.shear_strain(self.strain) - history.shear_strain(
                self.committed_strain
            )
            if elastic:
                history.first_shear = True
        self.committed = self.trial
        self.committed_strain = self.strain
        self.committed_reversal = self.reversal
        self.void_ratio = self._void_ratio(self.strain)
        if self.params.memory:
            self.committed_memory_radius = self.memory_radius
            self.moduli = sanisand_moduli(
                self.params, self.committed.sigma, self.void_ratio, elastic
            )
        else:
            self.moduli = self._elastic_moduli(self.committed.sigma, self.void_ratio, elastic)

    def _increment(
        self,
        point: ManzariPoint,
        base: ManzariPoint,
        volume: Float64,
        dev: ManzariVector,
        first: Bool,
        forward: Bool = False,
        rk: Bool = False,
        rk45: Bool = False,
        rk_pressure: Float64 = 0.0,
        rk_stress: ManzariVector = _ZERO,
    ) -> _Increment:
        var flow = _flow(point, self.reversal, self.void_ratio, self.params)
        var p = self._pressure(point.sigma)
        if rk:
            p = max(p, _SMALL)
        # ForwardEuler declares a second local r inside the pressure guard.
        if rk45:
            p = rk_pressure
        var r = _ZERO if forward else _dev(rk_stress if rk45 else point.sigma) / p
        var nr = _dot(flow.normal, r)
        var bulk = self.moduli.bulk
        var shear = self.moduli.shear
        var kp = _TWO_THIRDS * p * flow.hardening * _dot(flow.bounding, flow.normal)
        var denominator = (
            kp
            + 2.0 * shear * (flow.b - flow.c * flow.normal_cube_trace)
            - bulk * flow.dilatancy * nr
        )
        if abs(denominator) < _SMALL:
            if not forward and not rk:
                return _Increment(
                    ManzariPoint(_ZERO, _ZERO, _ZERO, dev + volume * _IDENTITY), self.gamma, flow
                )
            denominator = _SMALL
        var gamma = (2.0 * shear * _mixed(flow.normal, dev) - bulk * volume * nr) / denominator
        var stress = (2.0 * shear) * (dev * _CONTRAVARIANT) + (bulk * volume) * _IDENTITY
        var negative_tolerance = _SMALL if first else 0.0
        if not forward and not rk and gamma < -negative_tolerance:
            var next_stress = base.sigma + stress
            var alpha = 3.0 * (
                _dev(next_stress) / _trace(next_stress) - _dev(base.sigma) / _trace(base.sigma)
            )
            return _Increment(ManzariPoint(stress, alpha, _ZERO, _ZERO), 0.0, flow)
        var positive_gamma = max(gamma, 0.0)
        stress += (
            (2.0 * shear) * flow.deviatoric_direction + (bulk * flow.dilatancy) * _IDENTITY
        ) * -positive_gamma
        var alpha = flow.bounding * (positive_gamma * _TWO_THIRDS * flow.hardening)
        var fabric = (self.params.fabric_limit * flow.normal + point.fabric) * (
            -positive_gamma * self.params.fabric_rate * max(-flow.dilatancy, 0.0)
        )
        var plastic = (flow.direction * _COVARIANT) * gamma
        return _Increment(ManzariPoint(stress, alpha, fabric, plastic), gamma, flow)

    def _correct(mut self, original: ManzariPoint, point: ManzariPoint) -> ManzariPoint:
        if not self.correct_stress:
            return point
        var p = self._pressure(point.sigma)
        var pmin = self.params.pressure_min() + self.params.residual_pressure()
        var result = point
        if p < pmin:
            result.sigma = pmin * _IDENTITY
            result.alpha = _ZERO
            return result
        var tolerance = self.params.yield_tolerance
        var yield_error = _yield(point.sigma, point.alpha, self.params)
        if abs(yield_error) < tolerance:
            return result
        var iterate = point
        var flow = _flow(iterate, self.reversal, self.void_ratio, self.params)
        for i in range(50):
            flow = _flow(iterate, self.reversal, self.void_ratio, self.params)
            var ds = self.moduli.stress(flow.direction * _COVARIANT)
            var da = (_TWO_THIRDS * flow.hardening) * flow.bounding
            var nr = _dot(flow.normal, _dev(iterate.sigma) / p)
            var grad = flow.normal - (_THIRD * nr) * _IDENTITY
            var grad_alpha = -p * flow.normal
            var step = yield_error / (_dot(grad, ds) - _dot(grad_alpha, da))
            var next_stress = iterate.sigma - step * ds
            var next_alpha = iterate.alpha + step * da
            if abs(_yield(next_stress, next_alpha, self.params)) < abs(yield_error):
                iterate.sigma = next_stress
                iterate.alpha = next_alpha
            else:
                step = yield_error / _dot(grad, grad)
                next_stress = iterate.sigma - step * grad
                if abs(_yield(next_stress, iterate.alpha, self.params)) >= abs(yield_error):
                    return result
                iterate.sigma = next_stress
            yield_error = _yield(iterate.sigma, iterate.alpha, self.params)
            if abs(yield_error) < tolerance:
                result.sigma = iterate.sigma
                result.alpha = iterate.alpha
                break
            if i == 49:
                if _yield(original.sigma, point.alpha, self.params) < tolerance:
                    var direction = point.sigma - original.sigma
                    var upper = 1.0
                    var lower = 0.0
                    var middle = 0.5
                    for _ in range(50):
                        var middle_error = _yield(
                            original.sigma + middle * direction, point.alpha, self.params
                        )
                        if abs(middle_error) < tolerance:
                            result.sigma = original.sigma + middle * direction
                            break
                        if middle_error < 0.0:
                            lower = middle
                        else:
                            upper = middle
                        middle = 0.5 * (upper + lower)
                else:
                    result.sigma = original.sigma
                    result.alpha = original.alpha
                    result.fabric = original.fabric
            p = self._pressure(result.sigma)
        result.elastic_strain = original.elastic_strain + self.moduli.compliance(
            result.sigma - original.sigma
        )
        self.cep = _elastic_plastic_tangent(
            result.sigma, self.gamma, self.moduli, flow, self.params.residual_pressure()
        )
        self.consistent = self.cep
        return result

    def _modified_euler(
        mut self, initial: ManzariPoint, start: ManzariVector, end: ManzariVector
    ) -> ManzariPoint:
        var change = end - start
        var dev = _dev(change)
        var trace = _trace(change)
        var point = initial
        point.elastic_strain += change
        self.ce = self.moduli.tangent()
        if (
            self._pressure(point.sigma)
            < self.params.pressure_min() + self.params.residual_pressure()
        ):
            point.sigma = _dev(point.sigma) + self.params.pressure_min() * _IDENTITY
        self.consistent = SoilTangent(fill=0.0)
        var t = 0.0
        var dt = 1.0
        var dt_min = 1e-6
        var tolerance = 1e-4
        var first_tangent = SoilTangent(fill=0.0)
        while t < 1.0:
            self.void_ratio = self._void_ratio(end + t * change)
            var initial_point = point
            var first = self._increment(point, point, dt * trace, dt * dev, True)
            self.gamma = first.gamma
            var predict = first.applied(point)
            if self._pressure(predict.sigma) < self.params.residual_pressure():
                if dt == dt_min:
                    return point
                dt = max(0.1 * dt, dt_min)
                continue
            # Neutral first increments leave the previous substep's tangent.
            var first_p = self._pressure(point.sigma)
            var first_flow = first.flow
            var denominator = (
                _TWO_THIRDS
                * first_p
                * first_flow.hardening
                * _dot(first_flow.bounding, first_flow.normal)
                + (
                    2.0
                    * self.moduli.shear
                    * (first_flow.b - first_flow.c * first_flow.normal_cube_trace)
                )
                - self.moduli.bulk
                * first_flow.dilatancy
                * _dot(first_flow.normal, _dev(point.sigma) / first_p)
            )
            if abs(denominator) >= _SMALL:
                first_tangent = _elastic_plastic_tangent(
                    predict.sigma,
                    self.gamma,
                    self.moduli,
                    first_flow,
                    self.params.residual_pressure(),
                )
            var second = self._increment(predict, initial_point, dt * trace, dt * dev, False)
            self.gamma = second.gamma
            var second_tangent = _elastic_plastic_tangent(
                predict.sigma, self.gamma, self.moduli, second.flow, self.params.residual_pressure()
            )
            var sigma = (first.point.sigma + second.point.sigma) * 0.5 + point.sigma
            var alpha = (first.point.alpha + second.point.alpha) * 0.5 + point.alpha
            var fabric = (first.point.fabric + second.point.fabric) * 0.5 + point.fabric
            if self._pressure(sigma) < self.params.residual_pressure():
                if dt == dt_min:
                    return point
                dt = max(0.1 * dt, dt_min)
                continue
            var plastic = 0.5 * (first.point.elastic_strain + second.point.elastic_strain)
            var stress_norm = _norm(point.sigma)
            var error = _norm(second.point.sigma - first.point.sigma)
            if stress_norm >= 0.5:
                error /= 2.0 * stress_norm
            if error > tolerance:
                if dt == dt_min:
                    point.elastic_strain -= plastic
                    point.sigma = sigma
                    var eta = sqrt(13.5) * _norm(_dev(sigma)) / _trace(sigma)
                    if eta > self.params.critical_ratio:
                        point.sigma = (
                            _THIRD * _trace(sigma)
                        ) * _IDENTITY + self.params.critical_ratio / eta * _dev(sigma)
                    point.alpha = initial.alpha + 3.0 * (
                        _dev(point.sigma) / _trace(point.sigma)
                        - _dev(initial.sigma) / _trace(initial.sigma)
                    )
                    t += dt
                dt = max(max(0.8 * sqrt(tolerance / error), 0.1) * dt, dt_min)
            else:
                point = ManzariPoint(sigma, alpha, fabric, point.elastic_strain - plastic)
                point = self._correct(initial, point)
                t += dt
                if self.params.tangent_type > 1:
                    self._accumulate_consistent(first_tangent, second_tangent, t)
                dt = min(max(max(0.8 * sqrt(tolerance / error), 0.5) * dt, dt_min), 1.0 - t)
        return point

    def _accumulate_consistent(mut self, first: SoilTangent, second: SoilTangent, t: Float64):
        var tangent = SoilTangent(fill=0.0)
        for i in range(36):
            tangent[i] = (first[i] + second[i]) * 0.5
        var moduli = self.moduli
        self._compose_tangent(tangent, t, moduli)

    def _compose_tangent(mut self, tangent: SoilTangent, t: Float64, moduli: _Moduli):
        var compliance = SoilTangent(fill=0.0)
        var bulk = moduli.bulk
        var shear = moduli.shear
        for i in range(6):
            for j in range(6):
                if i < 3 and j < 3:
                    compliance[6 * i + j] = 1.0 / (9.0 * bulk) + (
                        1.0 / (3.0 * shear) if i == j else -1.0 / (6.0 * shear)
                    )
                elif i == j:
                    compliance[6 * i + j] = 1.0 / shear
        var accumulated = _matmul(compliance, self.consistent)
        for i in range(6):
            accumulated[7 * i] += t
        self.consistent = _matmul(tangent, accumulated)

    def _forward_euler(
        mut self, base: ManzariPoint, start: ManzariVector, end: ManzariVector
    ) -> ManzariPoint:
        var strain = end - start
        self.void_ratio = self._void_ratio(start)
        var delta = self._increment(base, base, _trace(strain), _dev(strain), True, forward=True)
        self.gamma = delta.gamma
        self.void_ratio = self._void_ratio(end)
        self.ce = self.moduli.tangent()
        self.cep = self.ce
        if self.gamma > 0.0:
            var flow = delta.flow
            var p = self._pressure(base.sigma)
            var kp = _TWO_THIRDS * p * flow.hardening * _dot(flow.bounding, flow.normal)
            var div = kp + 2.0 * self.moduli.shear * (flow.b - flow.c * flow.normal_cube_trace)
            if abs(div) < _SMALL:
                div = _SMALL
            var left = (2.0 * self.moduli.shear) * flow.deviatoric_direction + (
                self.moduli.bulk * flow.dilatancy
            ) * _IDENTITY
            var right = (2.0 * self.moduli.shear) * flow.normal
            for i in range(6):
                for j in range(6):
                    self.cep[6 * i + j] -= left[i] * right[j] / div
        self.consistent = self.cep
        var result = delta.applied(base)
        result.elastic_strain += strain - delta.point.elastic_strain
        return result

    def _rk_stage(
        mut self, base: ManzariPoint, at: ManzariPoint, volume: Float64, dev: ManzariVector
    ) -> _Increment:
        self.moduli = _moduli(at.sigma, self.params, False)
        self.ce = self.moduli.tangent()
        return self._increment(at, base, volume, dev, True, rk=True)

    def _runge_kutta(
        mut self, base: ManzariPoint, start: ManzariVector, end: ManzariVector
    ) -> ManzariPoint:
        var strain = end - start
        var volume = _trace(strain)
        var dev = _dev(strain)
        self.void_ratio = self._void_ratio(start)
        var first = self._rk_stage(base, base, volume, dev)
        var middle = _combine_point(base, first.point, 0.5)
        var second = self._rk_stage(base, middle, 0.5 * volume, 0.5 * dev)
        middle = _combine_point(base, second.point, 0.5)
        var third = self._rk_stage(base, middle, 0.5 * volume, 0.5 * dev)
        var last = _combine_point(base, third.point, 1.0)
        var fourth = self._rk_stage(base, last, volume, dev)
        self.gamma = fourth.gamma
        self.void_ratio = self._void_ratio(end)
        var result = _weighted_increment(first.point, fourth.point, second.point, third.point)
        result.sigma += base.sigma
        result.alpha += base.alpha
        result.fabric += base.fabric
        result.elastic_strain = base.elastic_strain + strain - result.elastic_strain
        return result

    def _runge_kutta_45(
        mut self, base: ManzariPoint, start: ManzariVector, end: ManzariVector
    ) -> ManzariPoint:
        var change = end - start
        var volume = _trace(change)
        var dev = _dev(change)
        var point = base
        point.elastic_strain += change
        self.moduli = _moduli(base.sigma, self.params, False)
        var initial_moduli = self.moduli
        self.ce = self.moduli.tangent()
        self.consistent = SoilTangent(fill=0.0)
        var pressure = _THIRD * _trace(point.sigma)
        var minimum = self.params.pressure_min()
        if pressure < minimum:
            point.sigma = _dev(point.sigma) + minimum * _IDENTITY
            pressure = _THIRD * _trace(point.sigma)

        var t = 0.0
        var dt = 1.0
        var dt_min = 1e-3
        var tolerance = self.params.residual_tolerance
        var last_tangent = SoilTangent(fill=0.0)
        var tableau: Array[Float64, 36] = [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.5,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.25,
            0.25,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            2.0,
            0.0,
            0.0,
            0.0,
            7.0,
            10.0,
            0.0,
            1.0,
            0.0,
            0.0,
            28.0,
            -125.0,
            546.0,
            54.0,
            -378.0,
            0.0,
        ]
        var divisors: Array[Float64, 6] = [1.0, 1.0, 1.0, 1.0, 27.0, 625.0]
        var solution: Array[Float64, 6] = [14.0, 0.0, 0.0, 35.0, 162.0, 125.0]
        var error_weights: Array[Float64, 6] = [-42.0, 0.0, -224.0, -21.0, 162.0, 125.0]
        while t < 1.0:
            self.void_ratio = self._void_ratio(end + t * change)
            var increments: List[ManzariPoint] = []
            var tangents: List[SoilTangent] = []
            for i in range(6):
                var sum = ManzariPoint(_ZERO, _ZERO, _ZERO, _ZERO)
                for j in range(i):
                    var coefficient = tableau[6 * i + j]
                    if coefficient != 0.0:
                        sum = _combine_point(sum, increments[j], coefficient)
                var predictor = _combine_point(point, sum, 1.0 / divisors[i])
                if i != 1:
                    self.moduli = _moduli(predictor.sigma, self.params, False)
                var increment = self._increment(
                    predictor,
                    point,
                    dt * volume,
                    dt * dev,
                    True,
                    rk=True,
                    rk45=True,
                    rk_pressure=pressure,
                    rk_stress=point.sigma,
                )
                self.gamma = increment.gamma
                var result = increment.point
                # OpenSees assigns no backstress increment at stages three and four.
                if i == 2 or i == 3:
                    result.alpha = _ZERO
                increments.append(result)
                if self.params.tangent_type > 0:
                    tangents.append(
                        _elastic_plastic_tangent(
                            predictor.sigma,
                            self.gamma,
                            self.moduli,
                            increment.flow,
                            self.params.residual_pressure(),
                        )
                    )

            var delta = ManzariPoint(_ZERO, _ZERO, _ZERO, _ZERO)
            var shear_error = _ZERO
            var alpha_error = _ZERO
            for i in range(6):
                var value = increments[i]
                var weight = solution[i]
                if weight != 0.0:
                    delta = _combine_point(delta, value, weight)
                    delta.elastic_strain += weight * value.elastic_strain
                weight = error_weights[i]
                if weight != 0.0:
                    shear_error += weight * value.sigma
                    alpha_error += weight * value.alpha
            var predictor = _combine_point(point, delta, 1.0 / 336.0)
            pressure = _THIRD * _trace(predictor.sigma)
            if pressure < 0.0:
                if dt == dt_min:
                    return point
                dt = max(0.1 * dt, dt_min)
                continue
            var stress_norm = _norm(point.sigma)
            var alpha_norm = _norm(point.alpha)
            var err1 = _norm(shear_error) / 336.0
            var err2 = _norm(alpha_error) / 336.0
            if stress_norm >= 0.5:
                err1 /= 2.0 * stress_norm
            if alpha_norm >= 0.5:
                err2 /= 2.0 * alpha_norm
            var error = max(err1, err2)
            if error > tolerance:
                if dt == dt_min:
                    point.elastic_strain -= delta.elastic_strain / 336.0
                    point.sigma = predictor.sigma
                    var eta = sqrt(13.5) * _norm(_dev(point.sigma)) / _trace(point.sigma)
                    if eta > self.params.critical_ratio:
                        point.sigma = (
                            _THIRD * _trace(point.sigma)
                        ) * _IDENTITY + self.params.critical_ratio / eta * _dev(point.sigma)
                    point.alpha = base.alpha + 3.0 * (
                        _dev(point.sigma) / _trace(point.sigma)
                        - _dev(base.sigma) / _trace(base.sigma)
                    )
                    t += dt
                dt = max(max(0.8 * sqrt(tolerance / error), 0.1) * dt, dt_min)
            else:
                point.sigma = predictor.sigma
                point.alpha = predictor.alpha
                point.fabric = predictor.fabric
                point.elastic_strain -= delta.elastic_strain / 336.0
                t += dt
                if self.params.tangent_type > 0:
                    for j in range(36):
                        var weighted = 0.0
                        for i in range(6):
                            weighted += solution[i] * tangents[i][j]
                        last_tangent[j] = weighted / 336.0
                    self._compose_tangent(last_tangent, t, initial_moduli)
                if error == 0.0:
                    dt = 1.0 - t
                else:
                    var q = max(0.8 * pow(tolerance / error, 0.2), 0.5)
                    dt = min(max(q * dt, dt_min), 1.0 - t)
        self.cep = last_tangent
        return point

    def _integrate_explicit(
        mut self, base: ManzariPoint, start: ManzariVector, end: ManzariVector
    ) -> ManzariPoint:
        var scheme = self.params.scheme
        if scheme == 45:
            return self._runge_kutta_45(base, start, end)
        if scheme == 3:
            return self._runge_kutta(base, start, end)
        if scheme == 5:
            return self._forward_euler(base, start, end)
        if scheme == 4 or scheme == 6 or scheme == 0:
            var point = self._energy_integrator(base, start, end, scheme)
            var change = end - start
            if _mixed(change, point.sigma - base.sigma) > 1e-4:
                # The source passes output-only local moduli into the two substeps.
                # RK initializes them itself. Forward and Modified Euler do not.
                if scheme != 6:
                    abort("ManzariDafalias energy substeps use undefined OpenSees moduli")
                var gamma = self.gamma
                var ratio = self.void_ratio
                var moduli = self.moduli
                var middle = start + change / 2.0
                var half = self._energy_integrator(base, start, middle, scheme)
                half.elastic_strain = base.elastic_strain
                point = self._energy_integrator(half, middle, end, scheme)
                self.moduli = moduli
                self.gamma = gamma
                self.void_ratio = ratio
            return point
        if scheme == 7 or scheme == 8 or scheme == 9:
            self.gamma = 0.0
            var strain = end - start
            var peak = 0.0
            for i in range(6):
                peak = max(peak, abs(strain[i]))
            if peak > 1e-5:
                abort("ManzariDafalias strain substeps use undefined OpenSees moduli")
            return self._forward_euler(base, start, end)
        return self._modified_euler(base, start, end)

    def _energy_integrator(
        mut self, base: ManzariPoint, start: ManzariVector, end: ManzariVector, scheme: Int
    ) -> ManzariPoint:
        if scheme == 4:
            return self._forward_euler(base, start, end)
        if scheme == 6:
            return self._runge_kutta(base, start, end)
        return self._modified_euler(base, start, end)

    def _intersection(self, base: ManzariPoint, strain: ManzariVector, unloading: Bool) -> Float64:
        var d_sigma = _moduli(base.sigma, self.params, False).stress(strain)
        var tolerance = self.params.yield_tolerance
        var lower = 0.0
        var upper = 1.0
        if unloading:
            for _ in range(19):
                var fraction = upper - (upper - lower) / 2.0
                var error = _yield(base.sigma + fraction * d_sigma, base.alpha, self.params)
                if error > tolerance:
                    upper = fraction
                elif error < -tolerance:
                    lower = fraction
                    break
                else:
                    return fraction
        var low = _yield(base.sigma + lower * d_sigma, base.alpha, self.params)
        var high = _yield(base.sigma + upper * d_sigma, base.alpha, self.params)
        for _ in range(10):
            var fraction = upper - high * (upper - lower) / (high - low)
            var error = _yield(base.sigma + fraction * d_sigma, base.alpha, self.params)
            if abs(error) < tolerance:
                return 0.0 if fraction < _SMALL else (1.0 if fraction > 1.0 - _SMALL else fraction)
            if error * low < 0.0:
                high = error
                upper = fraction
            else:
                high = high * low / (low + error)
                low = error
                lower = fraction
        return 0.0

    def set_trial(mut self, external_strain: ManzariVector, elastic: Bool):
        self.strain = -external_strain
        if self.ramberg_osgood:
            self._update_ramberg_osgood_reversal(elastic)
        var change = self.strain - self.committed_strain
        var base = self.committed
        var prior_change = _ZERO
        for i in range(6):
            for j in range(6):
                prior_change[i] += self.ce[6 * i + j] * change[j]
        self.reversal = (
            base.alpha if _dot(base.alpha - self.committed_reversal, prior_change)
            < 0.0 else self.committed_reversal
        )
        self.void_ratio = self._void_ratio(self.strain)
        if self.params.memory:
            self._set_sanisand_trial(change, elastic)
            return
        self.trial.elastic_strain = base.elastic_strain + change
        if elastic:
            self.moduli = _moduli(base.sigma, self.params, True)
            self.ce = self.moduli.tangent()
            self.cep = self.ce
            self.consistent = self.ce
            self.trial.sigma = base.sigma + self.moduli.stress(change)
            var p = self._pressure(self.trial.sigma)
            if p > _SMALL:
                self.trial.alpha = _dev(self.trial.sigma) / p
            return
        if self.params.scheme == 2:
            self.trial = self._backward_euler(base, self.committed_strain, self.strain, 0)
            return
        self._set_explicit_trial(base, self.committed_strain, self.strain)

    def _set_sanisand_trial(mut self, change: ManzariVector, elastic: Bool):
        ref params = self.params
        var base = self.committed
        var minimum = params.pressure_min()
        if elastic:
            self.moduli = sanisand_moduli(params, base.sigma, self.void_ratio, True)
            self.ce = self.moduli.tangent()
            self.cep = self.ce
            self.consistent = self.ce
            self.trial.elastic_strain = base.elastic_strain + change
            self.trial.sigma = base.sigma + self.moduli.stress(change)
            var pressure = _THIRD * _trace(self.trial.sigma)
            if pressure > minimum:
                self.trial.alpha = _dev(self.trial.sigma) / pressure
                self.trial.fabric = self.trial.alpha
            return

        var scheme = params.scheme
        if scheme == 2:
            return
        if scheme == 0 or scheme == 4 or (6 <= scheme and scheme <= 9):
            abort("SAniSandMS does not implement the selected explicit subdivision scheme")

        self.trial.elastic_strain = base.elastic_strain + change
        self.ce = self.moduli.tangent()
        var ds = self.moduli.stress(change)
        self.trial.sigma = base.sigma + ds
        var tolerance = params.yield_tolerance
        if _norm(change) < _SMALL:
            return
        if _THIRD * _trace(self.trial.sigma) >= minimum and (
            sanisand_yield(params, self.trial.sigma, base.alpha) <= tolerance
        ):
            self.trial.alpha = base.alpha
            self.trial.fabric = base.fabric
            self.memory_radius = self.committed_memory_radius
            self.gamma = 0.0
            self.cep = self.ce
            self.consistent = self.ce
            return

        var committed_yield = sanisand_yield(params, base.sigma, base.alpha)
        if _THIRD * _trace(base.sigma) < 0.0 or scheme == 1 or abs(committed_yield) == tolerance:
            return
        var fraction = 0.0
        if committed_yield < -tolerance:
            fraction = sanisand_intersection(params, base, self.committed_strain, change, False)
        elif abs(committed_yield) < tolerance:
            var length = _norm(ds)
            if _dot(sanisand_normal(params, base.sigma, base.alpha), ds) / (
                1.0 if length == 0.0 else length
            ) <= -sqrt(tolerance):
                fraction = sanisand_intersection(params, base, self.committed_strain, change, True)
        var elastic_strain = fraction * change
        var point = SAniSandState(
            base.sigma + self.moduli.stress(elastic_strain),
            base.alpha,
            base.fabric,
            base.elastic_strain + elastic_strain,
            self.committed_memory_radius[0],
            self.committed_memory_radius[1],
        )
        var result = sanisand_integrate(
            params, point, self.reversal, self.committed_strain + elastic_strain, self.strain
        )
        self.ce = result.initial.tangent()
        self.moduli = result.moduli
        self.consistent = result.tangent
        self.gamma = result.multiplier
        self.trial = ManzariPoint(
            result.point.stress,
            result.point.alpha,
            result.point.center,
            result.point.elastic_strain,
        )
        self.memory_radius = (result.point.expansion, result.point.contraction)

    def _backward_euler(
        mut self,
        base: ManzariPoint,
        start: ManzariVector,
        end: ManzariVector,
        level: Int,
    ) -> ManzariPoint:
        var change = end - start
        self.void_ratio = self._void_ratio(end)
        self.moduli = _moduli(base.sigma, self.params, False)
        var moduli = self.moduli
        self.ce = moduli.tangent()
        self.cep = self.ce
        self.consistent = self.ce
        self.gamma = 0.0
        var trial = base
        trial.elastic_strain += change
        trial.sigma += moduli.stress(change)
        if _THIRD * _trace(trial.sigma) < self.params.pressure_min():
            self._set_explicit_trial(base, start, end)
            return self.trial
        if _yield(trial.sigma, trial.alpha, self.params) <= self.params.yield_tolerance:
            return trial
        var solution = trial
        var status = self._implicit_return(base, change, solution)
        if status == 1:
            var normal = _normal(solution.sigma, base.alpha, self._pressure(solution.sigma))
            var trial_normal = _normal(trial.sigma, base.alpha, self._pressure(trial.sigma))
            if _dot(normal, trial_normal) < 0.0:
                status = 0
        if status == 0 and level < 10:
            var middle = start + change / 2.0
            var half = self._backward_euler(base, start, middle, level + 1)
            # The OpenSees recursive branch leaves cEStrain at the parent
            # state when it begins its second half.
            half.elastic_strain = base.elastic_strain
            solution = self._backward_euler(half, middle, end, level + 1)
        elif status != 1:
            self.moduli = moduli
            self._set_explicit_trial(base, start, end)
            solution = self.trial
        var flow = _flow(solution, self.reversal, self.void_ratio, self.params)
        solution.elastic_strain = (
            base.elastic_strain + change - self.gamma * (flow.direction * _COVARIANT)
        )
        self.cep = _elastic_plastic_tangent(
            solution.sigma,
            self.gamma,
            self.moduli,
            flow,
            self.params.residual_pressure(),
        )
        return solution

    def _implicit_return(
        mut self,
        base: ManzariPoint,
        strain_change: ManzariVector,
        mut point: ManzariPoint,
    ) -> Int:
        var residual = self._implicit_residual(base, point, strain_change, self.gamma)
        var tolerance = (_array_norm(residual) + 1.0) * self.params.residual_tolerance
        for _ in range(30):
            if _array_norm(residual) < tolerance:
                return 1
            var flow = _flow(point, self.reversal, self.void_ratio, self.params)
            var gamma = (
                0.0 if abs(_dot(point.alpha - self.reversal, flow.normal)) <= _SMALL else self.gamma
            )
            var newton_residual = self._implicit_residual(base, point, strain_change, gamma)
            var jacobian = Array[Float64, 380](fill=0.0)
            self._assemble_implicit_jacobian(point, flow, gamma, jacobian)
            for i in range(19):
                jacobian[20 * i + 19] = -newton_residual[i]
            var change = _solve_implicit(jacobian, self.moduli.tangent())
            if not change:
                return -1
            ref delta = change.value()
            point.sigma += delta.stress
            point.alpha += delta.alpha
            point.fabric += delta.fabric
            self.consistent = delta.tangent
            self.gamma += delta.gamma
            residual = self._implicit_residual(base, point, strain_change, self.gamma)
        return 0

    def _implicit_residual(
        self,
        base: ManzariPoint,
        point: ManzariPoint,
        strain: ManzariVector,
        gamma: Float64,
    ) -> Array[Float64, 19]:
        var flow = _flow(point, self.reversal, self.void_ratio, self.params)
        var e = base.elastic_strain + self.moduli.compliance(point.sigma - base.sigma)
        var strain_error = (
            e - (base.elastic_strain + strain) + gamma * (flow.direction * _COVARIANT)
        )
        var a_bar = (_TWO_THIRDS * flow.hardening) * flow.bounding
        var z_bar = (-self.params.fabric_rate * max(-flow.dilatancy, 0.0)) * (
            self.params.fabric_limit * flow.normal + point.fabric
        )
        var alpha_error = point.alpha - base.alpha - gamma * a_bar
        var fabric_error = point.fabric - base.fabric - gamma * z_bar
        var result = Array[Float64, 19](fill=0.0)
        for i in range(6):
            result[i] = strain_error[i]
            result[6 + i] = alpha_error[i]
            result[12 + i] = fabric_error[i]
        result[18] = _yield(point.sigma, point.alpha, self.params)
        return result^

    def _assemble_implicit_jacobian(
        self,
        point: ManzariPoint,
        flow: _Flow,
        gamma: Float64,
        mut matrix: Array[Float64, 380],
    ):
        var params = self.params
        var p = max(_THIRD * _trace(point.sigma), _SMALL)
        var norm_r = _norm(_dev(point.sigma) - p * point.alpha)
        var alpha_distance = abs(_dot(point.alpha - self.reversal, flow.normal))
        var normal_square = _symmetric_product(flow.normal, flow.normal)
        var fabric_factor = params.dilatancy if _dot(point.fabric, flow.normal) > 0.0 else 0.0
        var dilation_gap = _ROOT_TWO_THIRDS * flow.dilation_radius - _dot(point.alpha, flow.normal)
        var z = params.fabric_limit * flow.normal + point.fabric
        var z_multiplier = params.fabric_rate * max(-flow.dilatancy, 0.0)
        var z_bar = -z_multiplier * z
        var a_bar = (_TWO_THIRDS * flow.hardening) * flow.bounding
        var contrast = (
            1.0 - params.compression_extension_ratio
        ) / params.compression_extension_ratio
        for column in range(18):
            var i = column % 6
            var basis = _ZERO
            basis[i] = 1.0
            var ds = basis if column < 6 else _ZERO
            var da = basis if column >= 6 and column < 12 else _ZERO
            var dz = basis if column >= 12 else _ZERO
            var dp = _THIRD * _trace(ds)
            var dn = _ZERO
            if norm_r != 0.0:
                dn = (
                    _dev(ds)
                    - dp * point.alpha
                    - flow.normal * _dot(flow.normal, ds)
                    + dp * _dot(point.alpha, flow.normal) * flow.normal
                    + p * (flow.normal * _dot(flow.normal, da) - da)
                ) / norm_r
            var dpsi = (
                dp
                * params.critical_line_exponent
                * params.critical_line_slope
                / params.atmospheric_pressure
                * pow(p / params.atmospheric_pressure, params.critical_line_exponent - 1.0)
            )
            var db0 = -flow.hardening_scale / (2.0 * p) * dp
            var dcos = 3.0 * sqrt(6.0) * _dot(normal_square, dn)
            var dshape = (flow.shape * flow.shape) * contrast / 2.0 * dcos
            var d_a = fabric_factor * (_dot(point.fabric, dn) + _dot(dz, flow.normal))
            var dh = 0.0
            if alpha_distance > _SMALL:
                dh = (
                    db0
                    - flow.hardening
                    * (_dot(da, flow.normal) + _dot(point.alpha - self.reversal, dn))
                ) / alpha_distance
            var d_alpha_d = (
                params.critical_ratio
                * exp(params.dilation_exponent * flow.psi)
                * (dshape + params.dilation_exponent * flow.shape * dpsi)
            )
            var d_alpha_b = (
                params.critical_ratio
                * exp(-params.bounding_exponent * flow.psi)
                * (dshape - params.bounding_exponent * flow.shape * dpsi)
            )
            var d_c = 3.0 * sqrt(1.5) * contrast * dshape
            var d_b = 1.5 * contrast * (dshape * flow.cos3 + flow.shape * dcos)
            var d_d = d_a * dilation_gap + flow.dilation_scale * (
                _ROOT_TWO_THIRDS * d_alpha_d - _dot(point.alpha, dn) - _dot(da, flow.normal)
            )
            if column < 6 and p < 0.05 * params.atmospheric_pressure:
                var exponent = exp(7.6349 - 7.2713 * p)
                var multiplier = 1.0 / (1.0 + exponent)
                d_d = multiplier * d_d - dp * max(flow.dilatancy, 0.0) * 7.2713 * exponent / pow(
                    1.0 + exponent, 2.0
                )
            var d_abar = _TWO_THIRDS * (
                dh * flow.bounding
                + _ROOT_TWO_THIRDS
                * flow.hardening
                * (d_alpha_b * flow.normal + flow.bounding_radius * dn)
                - flow.hardening * da
            )
            var d_r = (
                flow.b * dn
                + d_b * flow.normal
                - flow.c
                * (_symmetric_product(dn, flow.normal) + _symmetric_product(dn, flow.normal))
                - (normal_square - _THIRD * _IDENTITY) * d_c
                + (_THIRD * d_d) * _IDENTITY
            )
            var d_zbar = (
                params.fabric_rate * d_d if flow.dilatancy < 0.0 else 0.0
            ) * z - z_multiplier * (params.fabric_limit * dn + dz)
            var elastic = self.moduli.compliance(ds)
            var column_weight = 0.5 if i >= 3 else 1.0
            for row in range(6):
                var row_weight = 4.0 if row >= 3 else 1.0
                matrix[20 * row + column] = (
                    elastic[row] + gamma * row_weight * column_weight * d_r[row]
                )
                matrix[20 * (row + 6) + column] = da[row] - gamma * d_abar[row]
                matrix[20 * (row + 12) + column] = dz[row] - gamma * d_zbar[row]
            matrix[20 * 18 + column] = (
                _dot(flow.normal, ds)
                - dp * (_dot(flow.normal, point.alpha) + _ROOT_TWO_THIRDS * params.yield_ratio)
                - p * _dot(flow.normal, da)
            )

        var r = flow.direction * _COVARIANT
        for row in range(6):
            matrix[20 * row + 18] = r[row]
            matrix[20 * (row + 6) + 18] = -a_bar[row]
            matrix[20 * (row + 12) + 18] = -z_bar[row]

    def _set_explicit_trial(
        mut self, initial: ManzariPoint, start: ManzariVector, end: ManzariVector
    ):
        var change = end - start
        var base = initial
        self.void_ratio = self._void_ratio(end)
        self.trial.elastic_strain = initial.elastic_strain + change
        self.ce = self.moduli.tangent()
        var d_sigma = self.moduli.stress(change)
        self.trial.sigma = base.sigma + d_sigma
        var tolerance = self.params.yield_tolerance
        var trial_pressure = self._pressure(self.trial.sigma)
        if (
            trial_pressure >= self.params.residual_pressure()
            and _yield(self.trial.sigma, base.alpha, self.params) <= tolerance
        ):
            self.trial.alpha = base.alpha
            self.trial.fabric = base.fabric
            self.gamma = 0.0
            self.cep = self.ce
            self.consistent = self.ce
            return
        var base_pressure = self._pressure(base.sigma)
        if base_pressure < self.params.residual_pressure():
            self.trial.sigma = self.params.pressure_min() * _IDENTITY
            self.trial.alpha = _ZERO
            return
        var fraction = 0.0
        var base_yield = _yield(base.sigma, base.alpha, self.params)
        if base_yield < -tolerance:
            fraction = self._intersection(base, change, False)
        elif abs(base_yield) < tolerance:
            var direction = _normal(base.sigma, base.alpha, base_pressure)
            var magnitude = _norm(d_sigma)
            if _dot(direction, d_sigma) / (1.0 if magnitude == 0.0 else magnitude) <= -sqrt(
                tolerance
            ):
                fraction = self._intersection(base, change, True)
        elif base_yield == tolerance or base_yield == -tolerance:
            return
        var extra_strain = fraction * change
        base.elastic_strain += extra_strain
        base.sigma += self.moduli.stress(extra_strain)
        self.trial = self._integrate_explicit(base, start + extra_strain, end)


def _combine_point(base: ManzariPoint, change: ManzariPoint, factor: Float64) -> ManzariPoint:
    return ManzariPoint(
        base.sigma + factor * change.sigma,
        base.alpha + factor * change.alpha,
        base.fabric + factor * change.fabric,
        base.elastic_strain,
    )


def _weighted_increment(
    first: ManzariPoint, last: ManzariPoint, second: ManzariPoint, third: ManzariPoint
) -> ManzariPoint:
    return ManzariPoint(
        (first.sigma + last.sigma + 2.0 * (second.sigma + third.sigma)) / 6.0,
        (first.alpha + last.alpha + 2.0 * (second.alpha + third.alpha)) / 6.0,
        (first.fabric + last.fabric + 2.0 * (second.fabric + third.fabric)) / 6.0,
        (
            first.elastic_strain
            + last.elastic_strain
            + 2.0 * (second.elastic_strain + third.elastic_strain)
        )
        / 6.0,
    )


def _array_norm(values: Array[Float64, 19]) -> Float64:
    var magnitude = 0.0
    for i in range(19):
        magnitude += values[i] * values[i]
    return sqrt(magnitude)


@fieldwise_init
struct _ReturnCorrection(Movable):
    var stress: ManzariVector
    var alpha: ManzariVector
    var fabric: ManzariVector
    var gamma: Float64
    var tangent: SoilTangent


def _block(matrix: Array[Float64, 380], row: Int, column: Int) -> SoilTangent:
    var result = SoilTangent(fill=0.0)
    for i in range(6):
        for j in range(6):
            result[6 * i + j] = matrix[20 * (6 * row + i) + 6 * column + j]
    return result


def _column(matrix: Array[Float64, 380], row: Int, column: Int) -> ManzariVector:
    var result = _ZERO
    for i in range(6):
        result[i] = matrix[20 * (6 * row + i) + column]
    return result


def _last_row(matrix: Array[Float64, 380], column: Int) -> ManzariVector:
    var result = _ZERO
    for i in range(6):
        result[i] = matrix[20 * 18 + 6 * column + i]
    return result


def _matvec(mat: SoilTangent, vector: ManzariVector, transpose: Bool = False) -> ManzariVector:
    var result = _ZERO
    for j in range(6):
        for i in range(6):
            var index = 6 * j + i if transpose else 6 * i + j
            result[i] += mat[index] * vector[j]
    return result


def _matrix_scaled(mat: SoilTangent, scale: Float64) -> SoilTangent:
    var result = mat
    for i in range(36):
        result[i] *= scale
    return result


def _matrix_add(a: SoilTangent, b: SoilTangent) -> SoilTangent:
    var result = a
    for i in range(36):
        result[i] += b[i]
    return result


def _dyad(a: ManzariVector, b: ManzariVector) -> SoilTangent:
    var result = SoilTangent(fill=0.0)
    for i in range(6):
        for j in range(6):
            result[6 * i + j] = a[i] * b[j]
    return result


def _inverse(mat: SoilTangent) -> Optional[SoilTangent]:
    var a = mat
    var perm: Array[Int, 6] = [0, 1, 2, 3, 4, 5]
    for j in range(6):
        var pivot = j
        var magnitude = abs(a[6 * j + j])
        for i in range(j + 1, 6):
            var candidate = abs(a[6 * i + j])
            if candidate > magnitude:
                pivot = i
                magnitude = candidate
        if not magnitude > 0.0:
            return None
        if pivot != j:
            for k in range(6):
                var held = a[6 * pivot + k]
                a[6 * pivot + k] = a[6 * j + k]
                a[6 * j + k] = held
            var held = perm[pivot]
            perm[pivot] = perm[j]
            perm[j] = held
        var diagonal = a[6 * j + j]
        for i in range(j + 1, 6):
            a[6 * i + j] /= diagonal
            for k in range(j + 1, 6):
                a[6 * i + k] -= a[6 * i + j] * a[6 * j + k]
    var inverse = SoilTangent(fill=0.0)
    for j in range(6):
        for i in range(6):
            var value = 1.0 if perm[i] == j else 0.0
            for k in range(i):
                value -= a[6 * i + k] * inverse[6 * k + j]
            inverse[6 * i + j] = value
        for i in range(5, -1, -1):
            var value = inverse[6 * i + j]
            for k in range(i + 1, 6):
                value -= a[6 * i + k] * inverse[6 * k + j]
            inverse[6 * i + j] = value / a[6 * i + i]
    return inverse


def _solve_implicit(
    matrix: Array[Float64, 380], elastic: SoilTangent
) -> Optional[_ReturnCorrection]:
    var alpha_inverse = _inverse(_block(matrix, 1, 1))
    var fabric_inverse = _inverse(_block(matrix, 2, 2))
    if not alpha_inverse or not fabric_inverse:
        return None
    var inverse_alpha = _matrix_scaled(alpha_inverse.value(), -1.0)
    var inverse_fabric = _matrix_scaled(fabric_inverse.value(), -1.0)
    var alpha_stress = _matmul(inverse_alpha, _block(matrix, 1, 0))
    var alpha_lambda = _matvec(inverse_alpha, _column(matrix, 1, 18))
    var alpha_constant = _matvec(inverse_alpha, -_column(matrix, 1, 19))
    var fabric_alpha = _block(matrix, 2, 1)
    var fabric_stress = _matmul(
        inverse_fabric,
        _matrix_add(_block(matrix, 2, 0), _matmul(fabric_alpha, alpha_stress)),
    )
    var fabric_lambda = _matvec(
        inverse_fabric,
        _column(matrix, 2, 18) + _matvec(fabric_alpha, alpha_lambda),
    )
    var fabric_constant = _matvec(
        inverse_fabric,
        -_column(matrix, 2, 19) + _matvec(fabric_alpha, alpha_constant),
    )
    var yield_alpha = _last_row(matrix, 1)
    var lambda_denominator = _mixed(yield_alpha, alpha_lambda)
    if lambda_denominator == 0.0:
        return None
    var inverse_lambda = -1.0 / lambda_denominator
    var lambda_stress = inverse_lambda * (
        _last_row(matrix, 0) + _matvec(alpha_stress, yield_alpha, True)
    )
    var lambda_constant = inverse_lambda * (
        -matrix[20 * 18 + 19] + _mixed(yield_alpha, alpha_constant)
    )
    var stress_alpha = _block(matrix, 0, 1)
    var stress_fabric = _block(matrix, 0, 2)
    var stress_lambda = _column(matrix, 0, 18)
    var stress_constant = (
        -_column(matrix, 0, 19)
        + _matvec(stress_alpha, alpha_lambda * lambda_constant + alpha_constant)
        + _matvec(stress_fabric, fabric_lambda * lambda_constant + fabric_constant)
        + stress_lambda * lambda_constant
    )
    var stress = _matrix_add(
        _block(matrix, 0, 0),
        _matmul(stress_alpha, _matrix_add(alpha_stress, _dyad(alpha_lambda, lambda_stress))),
    )
    stress = _matrix_add(
        stress,
        _matmul(stress_fabric, _matrix_add(fabric_stress, _dyad(fabric_lambda, lambda_stress))),
    )
    stress = _matrix_add(stress, _dyad(stress_lambda, lambda_stress))
    var inverse_stress = _inverse(_matmul(elastic, stress))
    if not inverse_stress:
        return None
    var compliance = _matmul(inverse_stress.value(), elastic)
    var ds = -_matvec(compliance, stress_constant)
    var gamma = _mixed(lambda_stress, ds) + lambda_constant
    if gamma != gamma:
        return None
    var da = _matvec(alpha_stress, ds) + gamma * alpha_lambda + alpha_constant
    var dz = _matvec(fabric_stress, ds) + gamma * fabric_lambda + fabric_constant
    return _ReturnCorrection(ds, da, dz, gamma, _matrix_scaled(compliance, -1.0))
