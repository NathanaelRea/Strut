from std.math import exp, pow, sqrt
from std.os import abort

from materials.cyc_liq_cp import (
    _add_mean_stress,
    _add_tangent_identity,
    _contract_elastic,
    _cutoff_volume,
    _elastic_tangent,
    _norm,
    _pressure,
    _stress_ratio_norm,
    _trace,
    _ATMOSPHERIC_PRESSURE,
    _MIN_PRESSURE,
    _ROOT32,
    _TOLERANCE,
)
from materials.multi_yield import SoilTangent, SoilVector, _add_scaled, _deviator, _dot, _scaled


@fieldwise_init
struct CycLiqCPSPDef(ImplicitlyCopyable):
    var G0: Float64
    var kappa: Float64
    var hardening: Float64
    var friction_ratio: Float64
    var reversible_1: Float64
    var reversible_2: Float64
    var reference_shear_strain: Float64
    var irreversible_exponent: Float64
    var irreversible_factor: Float64
    var critical_line_slope: Float64
    var critical_line_exponent: Float64
    var critical_void_ratio: Float64
    var bounding_exponent: Float64
    var dilation_exponent: Float64
    var initial_void_ratio: Float64
    var density: Float64

    def bulk(self, pressure: Float64) -> Float64:
        return (
            (1.0 + self.initial_void_ratio)
            / self.kappa
            * _ATMOSPHERIC_PRESSURE
            * sqrt(pressure / _ATMOSPHERIC_PRESSURE)
        )

    def shear(self, pressure: Float64) -> Float64:
        var offset = 2.97 - self.initial_void_ratio
        return (
            self.G0
            * _ATMOSPHERIC_PRESSURE
            * offset
            * offset
            / (1.0 + self.initial_void_ratio)
            * sqrt(pressure / _ATMOSPHERIC_PRESSURE)
        )

    def initial_tangent(self) -> SoilTangent:
        var bulk = self.bulk(_MIN_PRESSURE)
        return _elastic_tangent(bulk, 0.375 * bulk)

    def meridian(self, sin_three_theta: Float64) -> Float64:
        var sin_phi = 3.0 * self.friction_ratio / (self.friction_ratio + 6.0)
        var tan_phi = sin_phi / sqrt(1.0 - sin_phi * sin_phi)
        var extension = 2.0 * sqrt(3.0) * tan_phi / sqrt(3.0 + 4.0 * tan_phi * tan_phi)
        var sine_squared = sin_three_theta * sin_three_theta
        return 1.0 / (
            1.0
            + self.friction_ratio / 6.0 * (sin_three_theta + sine_squared)
            + (self.friction_ratio - extension) / extension * (1.0 - sine_squared)
        )


struct _History(ImplicitlyCopyable):
    var strain: SoilVector
    var stress: SoilVector
    var backstress: SoilVector
    var irreversible: Float64
    var reversible: Float64
    var elastic_volumetric: Float64
    var monotonic_shear: Float64

    def __init__(out self):
        var zero = SoilVector(fill=0.0)
        self.strain = zero
        self.stress = zero
        self.backstress = zero
        self.irreversible = 0.0
        self.reversible = 0.0
        self.elastic_volumetric = 0.0
        self.monotonic_shear = 0.0


struct CycLiqCPSPState(ImplicitlyCopyable):
    var trial: _History
    var committed: _History
    var tangent: SoilTangent
    var bulk: Float64
    var shear: Float64
    var peak_ratio: Float64
    var initialize_state: Bool
    var trial_current: Bool

    def __init__(out self, material: CycLiqCPSPDef):
        self.trial = _History()
        self.committed = self.trial
        self.trial.stress = _add_mean_stress(self.trial.stress, -_MIN_PRESSURE)
        self.bulk = material.bulk(_MIN_PRESSURE)
        self.shear = 0.375 * self.bulk
        self.tangent = _elastic_tangent(self.bulk, self.shear)
        self.peak_ratio = 0.0
        self.initialize_state = True
        self.trial_current = False

    def initial_tangent(self) -> SoilTangent:
        return _elastic_tangent(self.bulk, self.shear)

    def set_trial_strain(mut self, material: CycLiqCPSPDef, stage: Int, strain: SoilVector):
        self.trial.strain = strain
        var old_stress = _scaled(self.committed.stress, -1.0)
        var pressure = max(_trace(old_stress) / 3.0, _MIN_PRESSURE)
        var deviator = _deviator(old_stress)
        var increment = _add_scaled(self.committed.strain, strain, -1.0)
        for i in range(3, 6):
            increment[i] *= 0.5
        var volume = _trace(increment)
        var shear_increment = _deviator(increment)
        var scale = (1.0 + material.initial_void_ratio) / (2.0 * material.kappa)
        if stage == 1:
            self._plastic_step(material, pressure, deviator, volume, shear_increment, scale)
        elif stage == 0 or stage == 2:
            var next_pressure = pressure
            var predictor_shear: Float64
            if stage == 2:
                self.bulk = material.bulk(1000.0)
                self.shear = 0.375 * self.bulk
                predictor_shear = self.shear
                next_pressure += self.bulk * volume
            else:
                var root = sqrt(pressure / _ATMOSPHERIC_PRESSURE) + scale * volume
                next_pressure = _ATMOSPHERIC_PRESSURE * root * root
                predictor_shear = 0.375 * material.bulk((pressure + next_pressure) / 2.0)
                self.bulk = material.bulk(next_pressure)
                self.shear = 0.375 * self.bulk
            deviator = _add_scaled(deviator, shear_increment, 2.0 * predictor_shear)
            self.trial.stress = _scaled(_add_mean_stress(deviator, next_pressure), -1.0)
            self.tangent = self.initial_tangent()
            self.initialize_state = False

    def _plastic_step(
        mut self,
        material: CycLiqCPSPDef,
        mut pressure: Float64,
        mut deviator: SoilVector,
        volume: Float64,
        shear_increment: SoilVector,
        scale: Float64,
    ):
        var ratio = _scaled(deviator, 1.0 / pressure)
        if not self.initialize_state:
            self.peak_ratio = _stress_ratio_norm(ratio) / material.meridian(_ratio_sine(ratio))
            self.initialize_state = True
        var void_ratio = (1.0 + material.initial_void_ratio) * exp(
            _trace(self.committed.strain)
        ) - 1.0
        var psi = (
            void_ratio
            - material.critical_void_ratio
            + material.critical_line_slope
            * pow(pressure / _ATMOSPHERIC_PRESSURE, material.critical_line_exponent)
        )
        var bounding_ratio = material.friction_ratio * exp(-material.bounding_exponent * psi)
        var strain = self.trial.strain
        self.trial = self.committed
        self.trial.strain = strain
        var next_pressure = _pressure(pressure, scale, self.committed.elastic_volumetric + volume)
        var shear = material.shear((pressure + next_pressure) / 2.0)
        var next_deviator = _add_scaled(deviator, shear_increment, 2.0 * shear)
        var ratio_change = _add_scaled(_scaled(next_deviator, 1.0 / next_pressure), ratio, -1.0)
        var ratio_steps = Int(_stress_ratio_norm(ratio_change) / 0.05) + 1
        var strain_steps = Int(sqrt(2.0 / 3.0) * _norm(shear_increment) / 0.001) + 1
        var steps = min(100, max(ratio_steps, strain_steps))
        var sub_volume = volume / Float64(steps)
        var sub_shear = _scaled(shear_increment, 1.0 / Float64(steps))
        var multiplier = 0.0
        for _ in range(steps):
            var old = self.trial
            var elastic_volume = old.elastic_volumetric + sub_volume
            var cutoff = _cutoff_volume(pressure, scale)
            next_pressure = _pressure(pressure, scale, elastic_volume)
            var average = (pressure + next_pressure) / 2.0
            var bulk = material.bulk(average)
            shear = material.shear(average)
            next_deviator = _add_scaled(deviator, sub_shear, 2.0 * shear)
            ratio = _scaled(deviator, 1.0 / pressure)
            var next_ratio = _scaled(next_deviator, 1.0 / next_pressure)
            var projection = self._project(material, ratio, old.backstress, bounding_ratio)
            var bound = projection[0]
            var normal = projection[1]
            var projection_scale = _dot(ratio, normal)
            var phi = (
                _dot(_add_scaled(next_deviator, deviator, -1.0), normal)
                - (next_pressure - pressure) * projection_scale
            )
            var phi_ratio = _dot(_add_scaled(next_ratio, ratio, -1.0), normal)
            multiplier = 0.0
            var plastic_volume = 0.0
            if phi < _TOLERANCE or phi_ratio < _TOLERANCE:
                self.trial.backstress = ratio
                self.trial.monotonic_shear = 0.0
            elif phi > _TOLERANCE and phi_ratio > _TOLERANCE:
                var distance = _stress_ratio_norm(_add_scaled(bound, old.backstress, -1.0))
                if distance > _TOLERANCE:
                    var hardening = self._hardening(
                        material,
                        shear,
                        bounding_ratio,
                        projection[2],
                        distance,
                        _stress_ratio_norm(_add_scaled(ratio, old.backstress, -1.0)),
                    )
                    if abs(hardening) < _TOLERANCE:
                        hardening = -_TOLERANCE if hardening < 0.0 else _TOLERANCE
                    var dilation = self._dilation(
                        material, old, pressure, psi, bound, ratio, normal
                    )
                    var total_dilation = dilation[0] + dilation[1]
                    var bracketed = False
                    var lower = 0.0
                    var upper = 0.0
                    for iteration in range(10000):
                        if bracketed:
                            multiplier = 0.5 * (lower + upper)
                        else:
                            multiplier += phi / (
                                hardening + 2.0 * shear - bulk * total_dilation * projection_scale
                            )
                        plastic_volume = multiplier * total_dilation
                        elastic_volume = max(
                            cutoff, old.elastic_volumetric + sub_volume - plastic_volume
                        )
                        next_pressure = _pressure(pressure, scale, elastic_volume)
                        shear = material.shear((pressure + next_pressure) / 2.0)
                        next_deviator = _add_scaled(
                            deviator, _add_scaled(sub_shear, normal, -multiplier), 2.0 * shear
                        )
                        phi = (
                            _dot(_add_scaled(next_deviator, deviator, -1.0), normal)
                            - (next_pressure - pressure) * projection_scale
                            - hardening * multiplier
                        )
                        if abs(phi) <= _TOLERANCE:
                            break
                        if phi < -_TOLERANCE:
                            bracketed = True
                            upper = multiplier
                        elif bracketed:
                            lower = multiplier
                        if iteration == 9999:
                            abort("CycLiqCPSP: plastic multiplier iteration did not converge")
                    self.trial.irreversible = old.irreversible + multiplier * dilation[0]
                    self.trial.reversible = old.reversible + multiplier * dilation[1]
                    self.trial.monotonic_shear += multiplier
            next_ratio = _scaled(next_deviator, 1.0 / next_pressure)
            var ratio_norm = _stress_ratio_norm(next_ratio)
            if ratio_norm >= bounding_ratio / (1.0 + material.friction_ratio / 3.0) - _TOLERANCE:
                var magnitude = _norm(next_ratio)
                var unit_ratio = _scaled(next_ratio, 1.0 / magnitude)
                var cap = sqrt(2.0 / 3.0) * bounding_ratio * material.meridian(_sine(unit_ratio))
                if cap * cap - magnitude * magnitude < _TOLERANCE:
                    next_deviator = _scaled(next_deviator, 1.0 / (magnitude / cap + _TOLERANCE))
            self.trial.elastic_volumetric = (
                old.elastic_volumetric - elastic_volume + sub_volume - plastic_volume
            )
            pressure = next_pressure
            deviator = next_deviator
        self.trial.stress = _scaled(_add_mean_stress(deviator, pressure), -1.0)
        self.bulk = material.bulk(pressure)
        self.shear = material.shear(pressure)
        self.tangent = self.initial_tangent()
        if multiplier != 0.0:
            self._correct_tangent(material, pressure, deviator, psi, bounding_ratio)

    def _project(
        mut self,
        material: CycLiqCPSPDef,
        ratio: SoilVector,
        backstress: SoilVector,
        bounding_ratio: Float64,
    ) -> Tuple[SoilVector, SoilVector, Float64]:
        var norm_squared = _dot(ratio, ratio)
        var sine = _ratio_sine(ratio)
        var meridian = material.meridian(sine)
        var normalized_ratio = _stress_ratio_norm(ratio) / meridian
        if normalized_ratio > self.peak_ratio or normalized_ratio > bounding_ratio - _TOLERANCE:
            self.peak_ratio = normalized_ratio
        var root23 = sqrt(2.0 / 3.0)
        if norm_squared < _TOLERANCE and _dot(backstress, backstress) < _TOLERANCE:
            var normal = SoilVector(fill=0.0)
            normal[0] = 2.0 / sqrt(5.0)
            normal[1] = -1.0 / sqrt(5.0)
            normal[2] = normal[1]
            return (_scaled(normal, root23 * bounding_ratio), _scaled(normal, _ROOT32), meridian)
        var direction = _add_scaled(ratio, backstress, -1.0)
        if _norm(direction) < _TOLERANCE:
            var normal = _scaled(ratio, 1.0 / norm_squared)
            return (
                _scaled(normal, root23 * self.peak_ratio * sine),
                _scaled(normal, _ROOT32),
                meridian,
            )
        var low = 0.01 if _dot(backstress, backstress) < _TOLERANCE else 0.0
        var high = 1.0
        var left = _projection_point(material, backstress, direction, low, self.peak_ratio)
        var right = _projection_point(material, backstress, direction, high, self.peak_ratio)
        if abs(left[2]) <= 1.0e-5:
            return (left[0], _scaled(right[1], _ROOT32), right[3])
        if abs(right[2]) <= 1.0e-5:
            return (right[0], _scaled(right[1], _ROOT32), right[3])
        for _ in range(1024):
            if left[2] * right[2] <= 0.0:
                break
            low = high
            high *= 2.0
            left = right
            right = _projection_point(material, backstress, direction, high, self.peak_ratio)
        if abs(left[2]) <= 1.0e-5:
            return (left[0], _scaled(right[1], _ROOT32), right[3])
        if abs(right[2]) <= 1.0e-5:
            return (right[0], _scaled(right[1], _ROOT32), right[3])
        var left_value = left[2]
        for _ in range(1024):
            var beta = high - right[2] * (high - low) / (right[2] - left_value)
            var candidate = _projection_point(
                material, backstress, direction, beta, self.peak_ratio
            )
            if abs(candidate[2]) <= 1.0e-6:
                return (candidate[0], _scaled(candidate[1], _ROOT32), candidate[3])
            if candidate[2] * right[2] < 0.0:
                low = high
                left_value = right[2]
            else:
                left_value = right[2] * left_value / (right[2] + candidate[2])
            high = beta
            right = candidate
        abort("CycLiqCPSP: bounding surface projection did not converge")

    def _hardening(
        self,
        material: CycLiqCPSPDef,
        shear: Float64,
        bounding_ratio: Float64,
        meridian: Float64,
        bound_distance: Float64,
        distance: Float64,
    ) -> Float64:
        return (
            (2.0 / 3.0)
            * material.hardening
            * shear
            * meridian
            * (bounding_ratio / material.friction_ratio)
            * (bounding_ratio / self.peak_ratio * bound_distance / distance - 1.0)
        )

    def _dilation(
        self,
        material: CycLiqCPSPDef,
        history: _History,
        pressure: Float64,
        psi: Float64,
        bound: SoilVector,
        ratio: SoilVector,
        normal: SoilVector,
    ) -> Tuple[Float64, Float64]:
        var psi_factor = exp(material.dilation_exponent * psi)
        var target = _scaled(bound, material.friction_ratio * psi_factor / self.peak_ratio)
        var distance = sqrt(2.0 / 3.0) * _dot(_add_scaled(target, ratio, -1.0), normal)
        var chi = 0.0
        if history.irreversible > _TOLERANCE:
            chi = min(
                1.0, -material.irreversible_factor * history.reversible / history.irreversible
            )
        var reversible = material.reversible_1 * distance
        if reversible > 0.0:
            var term = -material.reversible_2 * chi
            reversible = term * term / pressure
            if -history.reversible < _TOLERANCE:
                reversible = 0.0
        var irreversible = 0.0
        if reversible > 0.0:
            irreversible = distance * exp(chi)
        if psi < 0.0:
            var offset = material.reference_shear_strain * (1.0 - psi_factor)
            var decay = offset / (offset + history.monotonic_shear)
            irreversible += decay * decay
        irreversible *= material.irreversible_factor * exp(
            material.dilation_exponent * psi - material.irreversible_exponent * history.irreversible
        )
        return (irreversible, reversible)

    def _correct_tangent(
        mut self,
        material: CycLiqCPSPDef,
        pressure: Float64,
        deviator: SoilVector,
        psi: Float64,
        bounding_ratio: Float64,
    ):
        var ratio = _scaled(deviator, 1.0 / pressure)
        var backstress = self.trial.backstress
        var projection = self._project(material, ratio, backstress, bounding_ratio)
        var bound = projection[0]
        var normal = projection[1]
        var left = _add_tangent_identity(normal, -_dot(ratio, normal) / 3.0)
        var hardening = max(
            0.01 * self.shear,
            self._hardening(
                material,
                self.shear,
                bounding_ratio,
                projection[2],
                _stress_ratio_norm(_add_scaled(bound, backstress, -1.0)),
                _stress_ratio_norm(_add_scaled(ratio, backstress, -1.0)),
            ),
        )
        var dilation = self._dilation(material, self.trial, pressure, psi, bound, ratio, normal)
        var total_dilation = (
            dilation[0] + dilation[1] if pressure >= _MIN_PRESSURE + _TOLERANCE else 0.0
        )
        var right = _add_tangent_identity(normal, total_dilation / 3.0)
        var stress_direction = _contract_elastic(right, self.bulk, self.shear)
        var yield_direction = _contract_elastic(left, self.bulk, self.shear)
        var denominator = hardening + _dot(yield_direction, right)
        for i in range(6):
            for j in range(6):
                self.tangent[6 * i + j] -= stress_direction[i] * yield_direction[j] / denominator

    def commit(mut self):
        self.committed = self.trial
        self.trial_current = False


def _sine(a: SoilVector) -> Float64:
    var cube_trace = a[0] * a[0] * a[0] + a[1] * a[1] * a[1] + a[2] * a[2] * a[2]
    cube_trace += (
        3.0
        * ((a[0] + a[1]) * a[3] * a[3] + (a[1] + a[2]) * a[4] * a[4] + (a[2] + a[0]) * a[5] * a[5])
        + 6.0 * a[3] * a[4] * a[5]
    )
    return min(1.0, max(-1.0, -sqrt(6.0) * cube_trace))


def _ratio_sine(ratio: SoilVector) -> Float64:
    var norm_squared = _dot(ratio, ratio)
    if norm_squared == 0.0:
        abort("CycLiqCPSP: zero stress ratio in the Lode angle calculation")
    return _sine(_scaled(ratio, 1.0 / norm_squared))


def _projection_point(
    material: CycLiqCPSPDef,
    backstress: SoilVector,
    direction: SoilVector,
    beta: Float64,
    peak: Float64,
) -> Tuple[SoilVector, SoilVector, Float64, Float64]:
    var point = _add_scaled(backstress, direction, beta)
    var normal = _scaled(point, 1.0 / _norm(point))
    var meridian = material.meridian(_sine(normal))
    var residual = _dot(
        _add_scaled(_scaled(normal, sqrt(2.0 / 3.0) * peak * meridian), point, -1.0), normal
    )
    return (point, normal, residual, meridian)
