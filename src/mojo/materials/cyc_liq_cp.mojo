from std.math import exp, sqrt
from std.os import abort

from materials.multi_yield import SoilTangent, SoilVector, _add_scaled, _deviator, _dot, _scaled

comptime _ATMOSPHERIC_PRESSURE = 101.0
comptime _MIN_PRESSURE = 0.5
comptime _TOLERANCE = 5.0e-9
comptime _ROOT32 = 1.224744871391589


def _trace(tensor: SoilVector) -> Float64:
    return tensor[0] + tensor[1] + tensor[2]


def _norm(tensor: SoilVector) -> Float64:
    return sqrt(_dot(tensor, tensor))


def _stress_ratio_norm(tensor: SoilVector) -> Float64:
    return _ROOT32 * _norm(tensor)


def _add_mean_stress(deviator: SoilVector, mean: Float64) -> SoilVector:
    var stress = deviator
    for i in range(3):
        stress[i] += mean
    return stress


def _elastic_tangent(bulk: Float64, shear: Float64) -> SoilTangent:
    var tangent = SoilTangent(fill=0.0)
    for i in range(3):
        for j in range(3):
            tangent[6 * i + j] = bulk + ((4.0 / 3.0) * shear if i == j else -(2.0 / 3.0) * shear)
        tangent[7 * (i + 3)] = shear
    return tangent


def _contract_elastic(tensor: SoilVector, bulk: Float64, shear: Float64) -> SoilVector:
    return _add_mean_stress(_scaled(_deviator(tensor), 2.0 * shear), bulk * _trace(tensor))


@fieldwise_init
struct CycLiqCPDef(ImplicitlyCopyable):
    var G0: Float64
    var kappa: Float64
    var hardening: Float64
    var friction_ratio: Float64
    var reversible_1: Float64
    var dilation_ratio: Float64
    var reversible_2: Float64
    var reference_shear_strain: Float64
    var irreversible_exponent: Float64
    var irreversible_factor: Float64
    var initial_void_ratio: Float64
    var density: Float64

    def bulk(self, void_ratio: Float64, pressure: Float64) -> Float64:
        return (
            (1.0 + void_ratio)
            / self.kappa
            * _ATMOSPHERIC_PRESSURE
            * sqrt(pressure / _ATMOSPHERIC_PRESSURE)
        )

    def shear(self, void_ratio: Float64, pressure: Float64) -> Float64:
        var distance = 2.97 - void_ratio
        return (
            self.G0
            * _ATMOSPHERIC_PRESSURE
            * (distance * distance / (1.0 + void_ratio))
            * sqrt(pressure / _ATMOSPHERIC_PRESSURE)
        )

    def initial_tangent(self) -> SoilTangent:
        return _elastic_tangent(
            self.bulk(self.initial_void_ratio, _MIN_PRESSURE),
            self.shear(self.initial_void_ratio, _MIN_PRESSURE),
        )


struct _History(ImplicitlyCopyable):
    var strain: SoilVector
    var stress: SoilVector
    var backstress: SoilVector
    var irreversible: Float64
    var reversible: Float64
    var elastic_volumetric: Float64
    var accumulated_volumetric: Float64
    var monotonic_shear: Float64

    def __init__(out self):
        var zero = SoilVector(fill=0.0)
        self.strain = zero
        self.stress = zero
        self.backstress = zero
        self.irreversible = 0.0
        self.reversible = 0.0
        self.elastic_volumetric = 0.0
        self.accumulated_volumetric = 0.0
        self.monotonic_shear = 0.0


# OpenSees CycLiqCP stores compression-positive work vectors and tension-positive history.
struct CycLiqCPState(ImplicitlyCopyable):
    var trial: _History
    var committed: _History
    var tangent: SoilTangent
    var bulk: Float64
    var shear: Float64
    var peak_ratio: Float64
    var initialize_state: Bool

    def __init__(out self, material: CycLiqCPDef):
        self.trial = _History()
        self.committed = self.trial
        self.bulk = material.bulk(material.initial_void_ratio, _MIN_PRESSURE)
        self.shear = material.shear(material.initial_void_ratio, _MIN_PRESSURE)
        self.tangent = _elastic_tangent(self.bulk, self.shear)
        self.peak_ratio = 0.0
        self.initialize_state = False
        self.trial.stress = _add_mean_stress(self.trial.stress, -_MIN_PRESSURE)

    def initial_tangent(self) -> SoilTangent:
        return _elastic_tangent(self.bulk, self.shear)

    def set_trial_strain(mut self, material: CycLiqCPDef, stage: Int, strain: SoilVector):
        self.trial.strain = strain
        var old_stress = _scaled(self.committed.stress, -1.0)
        var old_pressure = max(_trace(old_stress) / 3.0, _MIN_PRESSURE)
        var deviator = _deviator(old_stress)
        var increment = _add_scaled(self.committed.strain, strain, -1.0)
        for i in range(3, 6):
            increment[i] *= 0.5
        var volume = _trace(increment)
        var shear_increment = _deviator(increment)
        var void_ratio = (1.0 + material.initial_void_ratio) * exp(
            _trace(self.committed.strain)
        ) - 1.0
        var pressure_scale = (1.0 + void_ratio) / (2.0 * material.kappa)
        if stage == 0:
            var pressure_root = sqrt(old_pressure / _ATMOSPHERIC_PRESSURE) + pressure_scale * volume
            var pressure = _ATMOSPHERIC_PRESSURE * pressure_root * pressure_root
            var predictor_shear = material.shear(void_ratio, (old_pressure + pressure) / 2.0)
            deviator = _add_scaled(deviator, shear_increment, 2.0 * predictor_shear)
            self.bulk = material.bulk(void_ratio, pressure)
            self.shear = material.shear(void_ratio, pressure)
            self.tangent = _elastic_tangent(self.bulk, self.shear)
            self.trial.stress = _scaled(_add_mean_stress(deviator, pressure), -1.0)
            self.initialize_state = False
        elif stage == 1:
            self._plastic_step(
                material, old_pressure, deviator, volume, shear_increment, void_ratio
            )

    def _plastic_step(
        mut self,
        material: CycLiqCPDef,
        pressure: Float64,
        deviator: SoilVector,
        volume: Float64,
        shear_increment: SoilVector,
        void_ratio: Float64,
    ):
        var current_pressure = pressure
        var current_deviator = deviator
        var ratio = _scaled(deviator, 1.0 / pressure)
        var scale = (1.0 + void_ratio) / (2.0 * material.kappa)
        if not self.initialize_state:
            self.committed.accumulated_volumetric = 0.0
            self.peak_ratio = _stress_ratio_norm(ratio)
            self.initialize_state = True
        var saved_strain = self.trial.strain
        self.trial = self.committed
        self.trial.strain = saved_strain
        var trial_pressure = _pressure(pressure, scale, self.committed.elastic_volumetric + volume)
        var shear = material.shear(void_ratio, (pressure + trial_pressure) / 2.0)
        var trial_deviator = _add_scaled(deviator, shear_increment, 2.0 * shear)
        var increment_ratio = _add_scaled(
            _scaled(trial_deviator, 1.0 / trial_pressure), ratio, -1.0
        )
        var ratio_steps = Int(_stress_ratio_norm(increment_ratio) / 0.05) + 1
        var strain_steps = Int(sqrt(2.0 / 3.0) * _norm(shear_increment) / 0.001) + 1
        var steps = min(100, max(ratio_steps, strain_steps))
        var sub_volume = volume / Float64(steps)
        var sub_shear = _scaled(shear_increment, 1.0 / Float64(steps))
        var multiplier = 0.0
        var dilation_sign = 1.0
        for _ in range(steps):
            var previous = self.trial
            var elastic_volume = previous.elastic_volumetric + sub_volume
            var volume_change = 0.0
            multiplier = 0.0
            trial_pressure = _pressure(current_pressure, scale, elastic_volume)
            var average_pressure = (current_pressure + trial_pressure) / 2.0
            var bulk = material.bulk(void_ratio, average_pressure)
            shear = material.shear(void_ratio, average_pressure)
            trial_deviator = _add_scaled(current_deviator, sub_shear, 2.0 * shear)
            ratio = _scaled(current_deviator, 1.0 / current_pressure)
            var next_ratio = _scaled(trial_deviator, 1.0 / trial_pressure)
            var ratio_norm = min(_stress_ratio_norm(ratio), material.friction_ratio - _TOLERANCE)
            self.peak_ratio = max(
                ratio_norm, min(self.peak_ratio, material.friction_ratio - _TOLERANCE)
            )
            var bound = _bounding_ratio(previous.backstress, ratio, self.peak_ratio, ratio_norm)
            var normal = _loading_normal(bound)
            var normal_projection = _dot(ratio, normal)
            var yield_value = (
                _dot(_add_scaled(trial_deviator, current_deviator, -1.0), normal)
                - (trial_pressure - current_pressure) * normal_projection
            )
            var ratio_yield = _dot(_add_scaled(next_ratio, ratio, -1.0), normal)
            self.trial.accumulated_volumetric = self.committed.accumulated_volumetric + sub_volume
            if yield_value < _TOLERANCE or ratio_yield < _TOLERANCE:
                self.trial.monotonic_shear = 0.0
                self.trial.backstress = ratio
            elif yield_value > _TOLERANCE and ratio_yield > _TOLERANCE:
                var distance = _stress_ratio_norm(_add_scaled(ratio, previous.backstress, -1.0))
                var bound_distance = _stress_ratio_norm(
                    _add_scaled(bound, previous.backstress, -1.0)
                )
                if bound_distance > _TOLERANCE:
                    var hardening = max(
                        _TOLERANCE,
                        material.hardening
                        * shear
                        * (
                            material.friction_ratio / self.peak_ratio * bound_distance / distance
                            - 1.0
                        ),
                    )
                    dilation_sign = (
                        -1.0 if _dot(ratio, _add_scaled(next_ratio, ratio, -1.0)) < 0.0 else 1.0
                    )
                    var reversible = _reversible_dilation(
                        material,
                        ratio_norm,
                        dilation_sign,
                        previous.reversible,
                        self.committed.reversible,
                    )
                    var irreversible = _irreversible_dilation(
                        material, previous.irreversible, previous.monotonic_shear
                    )
                    var dilation = reversible + irreversible
                    var upper = 0.0
                    var lower = 0.0
                    var bisect = False
                    for _ in range(20001):
                        if bisect:
                            multiplier = 0.5 * (upper + lower)
                        else:
                            multiplier += yield_value / (
                                hardening + 3.0 * shear - bulk * dilation * normal_projection
                            )
                        volume_change = multiplier * dilation
                        elastic_volume = previous.elastic_volumetric + sub_volume - volume_change
                        self.trial.accumulated_volumetric = (
                            previous.accumulated_volumetric + sub_volume - volume_change
                        )
                        elastic_volume = max(
                            elastic_volume, _cutoff_volume(current_pressure, scale)
                        )
                        trial_pressure = _pressure(current_pressure, scale, elastic_volume)
                        shear = material.shear(
                            void_ratio, (current_pressure + trial_pressure) / 2.0
                        )
                        var plastic_shear = _add_scaled(sub_shear, normal, -multiplier)
                        trial_deviator = _add_scaled(current_deviator, plastic_shear, 2.0 * shear)
                        yield_value = (
                            _dot(_add_scaled(trial_deviator, current_deviator, -1.0), normal)
                            - (trial_pressure - current_pressure) * normal_projection
                            - hardening * multiplier
                        )
                        if yield_value < -_TOLERANCE:
                            bisect = True
                            upper = multiplier
                        if yield_value > _TOLERANCE and bisect:
                            lower = multiplier
                        self.trial.irreversible = previous.irreversible + multiplier * irreversible
                        self.trial.reversible = previous.reversible + multiplier * reversible
                        if abs(yield_value) <= _TOLERANCE:
                            break
                    self.trial.monotonic_shear = previous.monotonic_shear + multiplier
            var magnitude = _stress_ratio_norm(_scaled(trial_deviator, 1.0 / trial_pressure))
            if magnitude > material.friction_ratio:
                trial_deviator = _scaled(
                    trial_deviator, 1.0 / (magnitude / material.friction_ratio + _TOLERANCE)
                )
            magnitude = _stress_ratio_norm(trial_deviator) / trial_pressure
            if magnitude > material.friction_ratio:
                trial_deviator = _scaled(
                    trial_deviator, 1.0 / (magnitude / material.friction_ratio + _TOLERANCE)
                )
            self.trial.elastic_volumetric = (
                previous.elastic_volumetric - elastic_volume + sub_volume - volume_change
            )
            current_pressure = trial_pressure
            current_deviator = trial_deviator
        self.trial.stress = _scaled(_add_mean_stress(current_deviator, current_pressure), -1.0)
        self.bulk = material.bulk(void_ratio, current_pressure)
        self.shear = material.shear(void_ratio, current_pressure)
        self.tangent = self.initial_tangent()
        if multiplier != 0.0:
            self._correct_tangent(material, current_pressure, current_deviator, dilation_sign)

    def _correct_tangent(
        mut self,
        material: CycLiqCPDef,
        pressure: Float64,
        deviator: SoilVector,
        dilation_sign: Float64,
    ):
        var ratio = _scaled(deviator, 1.0 / pressure)
        var norm = _stress_ratio_norm(ratio)
        self.peak_ratio = max(self.peak_ratio, norm)
        var bound = _bounding_ratio(self.trial.backstress, ratio, self.peak_ratio, norm)
        var normal = _loading_normal(bound)
        var left = _add_tangent_identity(normal, -_dot(ratio, normal) / 3.0)
        var distance = _stress_ratio_norm(_add_scaled(ratio, self.trial.backstress, -1.0))
        var bound_distance = _stress_ratio_norm(_add_scaled(bound, self.trial.backstress, -1.0))
        var hardening = max(
            0.01 * self.shear,
            material.hardening
            * self.shear
            * (material.friction_ratio / self.peak_ratio * bound_distance / distance - 1.0),
        )
        var dilation = _reversible_dilation(
            material, norm, dilation_sign, self.committed.reversible, self.committed.reversible
        ) + _irreversible_dilation(material, self.trial.irreversible, self.trial.monotonic_shear)
        if pressure < _MIN_PRESSURE + _TOLERANCE:
            dilation = 0.0
        var right = _add_tangent_identity(normal, dilation / 3.0)
        var stress_direction = _contract_elastic(right, self.bulk, self.shear)
        var yield_direction = _contract_elastic(left, self.bulk, self.shear)
        var denominator = hardening + 8.0 * _dot(yield_direction, right)
        for i in range(6):
            for j in range(6):
                self.tangent[6 * i + j] -= stress_direction[i] * yield_direction[j] / denominator

    def commit(mut self):
        self.committed = self.trial


def _loading_normal(bound: SoilVector) -> SoilVector:
    var magnitude = _norm(bound)
    if magnitude == 0.0:
        abort("CycLiqCP: zero stress ratio in the plastic loading normal")
    return _scaled(bound, 1.5 / _ROOT32 / magnitude)


def _cutoff_volume(pressure: Float64, scale: Float64) -> Float64:
    return (
        -(sqrt(pressure / _ATMOSPHERIC_PRESSURE) - sqrt(_MIN_PRESSURE / _ATMOSPHERIC_PRESSURE))
        / scale
    )


def _pressure(pressure: Float64, scale: Float64, volume: Float64) -> Float64:
    if volume < _cutoff_volume(pressure, scale):
        return _MIN_PRESSURE
    var root = sqrt(pressure / _ATMOSPHERIC_PRESSURE) + scale * volume
    return _ATMOSPHERIC_PRESSURE * root * root


def _bounding_ratio(
    center: SoilVector, ratio: SoilVector, peak: Float64, norm: Float64
) -> SoilVector:
    if peak - norm <= _TOLERANCE:
        return ratio
    var radial = _add_scaled(ratio, center, -1.0)
    var a = _dot(radial, radial)
    var b = 2.0 * _dot(center, radial)
    var c = _dot(center, center) - (2.0 / 3.0) * peak * peak
    var discriminant = sqrt(b * b - 4.0 * a * c)
    var beta = (-b + discriminant) / 2.0 / a
    if beta < 1.0 - _TOLERANCE:
        beta = (-b - discriminant) / 2.0 / a
        if beta < 1.0 - _TOLERANCE:
            abort("CycLiqCP could not project onto the bounding surface")
    return _add_scaled(center, radial, beta)


def _reversible_dilation(
    material: CycLiqCPDef, ratio: Float64, sign: Float64, reversible: Float64, committed: Float64
) -> Float64:
    var dilation = material.reversible_1 * (material.dilation_ratio - sign * ratio)
    if dilation > 0.0:
        if -committed < _TOLERANCE:
            return 0.0
        var scaled = -material.reversible_2 * reversible
        return scaled * scaled
    return dilation


def _irreversible_dilation(material: CycLiqCPDef, irreversible: Float64, shear: Float64) -> Float64:
    var saturation = 1.0 + shear / material.reference_shear_strain
    return (
        material.irreversible_factor
        * exp(-material.irreversible_exponent * irreversible)
        / (saturation * saturation)
    )


def _add_tangent_identity(direction: SoilVector, scale: Float64) -> SoilVector:
    # The release OpenSees build reads the first nine column-major entries of
    # its 6x6 identity. Entries 0 and 7 land at xx and yz of the 3x3 tensor.
    # The symmetric elastic contraction uses the average of yz and zy.
    var result = direction
    result[0] += scale
    result[4] += 0.5 * scale
    return result
