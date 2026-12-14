from std.collections import List
from std.math import asin, sin, sqrt
from std.os import abort
from simd_math import pow_nonneg


from materials.multi_yield import (
    SoilVector,
    SoilTangent,
    SoilTensor,
    _LOW,
    _HIGH,
    _PI,
    _dot,
    _deviator,
    _scaled,
    _add_scaled,
    _equivalent,
    _positive_root,
    _Surface,
)


from materials.multi_yield_surface_clay import (
    clay_correction_tangent,
    clay_predictor_tangent,
    clay_total_tangent,
)


# Constitutive algorithm of OpenSees PressureIndependMultiYield (see COPYRIGHT.md).
struct PressureIndependMultiYieldDef(Copyable, Movable):
    var clay: Bool
    var density: Float64
    var cohesion: Float64
    var peak_shear_strain: Float64
    var shear: Float64
    var bulk: Float64
    var reference_pressure: Float64
    var residual_pressure: Float64
    var friction_angle: Float64
    var pressure_exponent: Float64
    var surfaces: List[_Surface]

    def __init__(
        out self,
        density: Float64,
        shear: Float64,
        bulk: Float64,
        cohesion: Float64,
        peak_shear_strain: Float64,
        friction_angle: Float64,
        reference_pressure: Float64,
        pressure_exponent: Float64,
        num_surfaces: Int,
        reduction_curve: List[Float64],
        clay: Bool = False,
    ):
        if shear <= 0.0 or bulk <= 0.0 or peak_shear_strain <= 0.0 or reference_pressure <= 0.0:
            abort(
                "PressureIndependMultiYield: moduli, peak strain, and reference pressure must be"
                " positive"
            )
        self.clay = clay
        self.density = max(density, 0.0)
        self.cohesion = max(cohesion, 0.0)
        self.peak_shear_strain = peak_shear_strain
        self.shear = shear
        self.bulk = bulk
        self.reference_pressure = reference_pressure
        self.residual_pressure = 0.0
        self.friction_angle = max(friction_angle, 0.0)
        self.pressure_exponent = max(pressure_exponent, 0.0)
        self.surfaces = [_Surface(0.0, 0.0)]
        var count = num_surfaces if clay else min(num_surfaces, 100)
        if count <= 0:
            count = 10
        var strength = max(cohesion, 0.0)
        if self.friction_angle == 0.0 and strength == 0.0:
            abort("PressureIndependMultiYield: cohesion and friction angle cannot both be zero")

        var cone_height = 1.0
        if len(reduction_curve) != 0:
            if count < 2 or len(reduction_curve) != 2 * count:
                abort("PressureIndependMultiYield: invalid reduction curve size")
            var peak = shear * reduction_curve[2 * count - 2] * reduction_curve[2 * count - 1]
            if clay and self.friction_angle == 0.0:
                self.cohesion = sqrt(3.0) * peak / 2.0
            if self.friction_angle > 0.0:
                var ratio = (sqrt(3.0) * peak - 2.0 * strength) / reference_pressure
                if ratio <= 0.0:
                    self.friction_angle = 0.0
                    if clay:
                        self.cohesion = sqrt(3.0) * peak / 2.0
                else:
                    var sin_phi = 3.0 * ratio / (6.0 + ratio)
                    if sin_phi > 1.0:
                        abort("PressureIndependMultiYield: invalid reduction curve friction angle")
                    self.friction_angle = asin(sin_phi) * 180.0 / _PI
                    self.residual_pressure = 2.0 * strength / ratio
                    if clay:
                        self.residual_pressure = max(0.01, self.residual_pressure)
                    cone_height = reference_pressure + self.residual_pressure
            for i in range(count):
                var strain = reduction_curve[2 * i]
                var stress = shear * reduction_curve[2 * i + 1] * strain
                var modulus = 0.0
                if i + 1 < count:
                    var next_strain = reduction_curve[2 * i + 2]
                    var next_stress = shear * reduction_curve[2 * i + 3] * next_strain
                    modulus = self._plastic_modulus(
                        2.0 * (next_stress - stress) / (next_strain - strain)
                    )
                    if modulus <= 0.0:
                        abort("PressureIndependMultiYield: invalid reduction curve plastic modulus")
                self.surfaces.append(_Surface(sqrt(3.0) * stress / cone_height, modulus))
        else:
            self._build_automatic_surfaces(count, self.shear)
        if self.friction_angle == 0.0:
            self.pressure_exponent = 0.0

    def _build_automatic_surfaces(mut self, count: Int, shear: Float64):
        self.surfaces = [_Surface(0.0, 0.0)]
        self.residual_pressure = 0.0
        var cone_height = 1.0
        var peak_shear = 2.0 * sqrt(2.0) * self.cohesion / 3.0
        if self.clay:
            peak_shear = self.cohesion
        if self.friction_angle > 0.0:
            var sin_phi = sin(self.friction_angle * _PI / 180.0)
            var ratio = 6.0 * sin_phi / (3.0 - sin_phi)
            self.residual_pressure = 3.0 * self.cohesion / (sqrt(2.0) * ratio)
            cone_height = self.reference_pressure + self.residual_pressure
            peak_shear = sqrt(2.0) * cone_height * ratio / 3.0
        var ref_strain = (
            self.peak_shear_strain * peak_shear / (shear * self.peak_shear_strain - peak_shear)
        )
        var increment = peak_shear / Float64(count)
        for i in range(1, count + 1):
            var stress = Float64(i) * increment
            var next_stress = stress + increment
            var size = 3.0 * stress / (sqrt(2.0) * cone_height)
            var modulus = 0.0
            if i < count:
                var strain = stress * ref_strain / (shear * ref_strain - stress)
                var next_strain = next_stress * ref_strain / (shear * ref_strain - next_stress)
                modulus = max(
                    0.0,
                    self._plastic_modulus_at_shear(
                        shear, 2.0 * (next_stress - stress) / (next_strain - strain)
                    ),
                )
            self.surfaces.append(_Surface(size, modulus))

    def _plastic_modulus(self, slope: Float64) -> Float64:
        return self._plastic_modulus_at_shear(self.shear, slope)

    @staticmethod
    def _plastic_modulus_at_shear(shear: Float64, slope: Float64) -> Float64:
        var elastic = 2.0 * shear
        if elastic - slope <= 0.0:
            return _HIGH
        return min(_HIGH, elastic * slope / (elastic - slope))


# The state keeps stress vectors and yield surfaces in 8-lane registers. Lanes 0-5 hold the
# xx, yy, zz, xy, yz and zx components. A surface row also keeps its size in lane 6 and its
# plastic modulus in lane 7. Each step repeats the scalar helpers in multi_yield.mojo lane by
# lane, with their reduction order, so results match them bit for bit.
#
# Why registers: the trial update used to index 6-component StaticTuple values with runtime
# loop counters. Those values lived on the stack, and each reload stalled on store forwarding,
# which dominated PIMY's cost. Keep new hot loops on _V lanes or compile-time (comptime) loops,
# not runtime-indexed StaticTuple loops.
comptime _V = SIMD[DType.float64, 8]
comptime _SIZE = 6
comptime _MODULUS = 7
# Shear components count twice in the deviatoric inner product.
comptime _DOT_WEIGHTS = _V(1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.0, 0.0)
comptime _CENTER_LANES = SIMD[DType.bool, 8](True, True, True, True, True, True, False, False)


@always_inline
def _load(a: SoilVector) -> _V:
    var v = _V(0.0)
    comptime for i in range(6):
        v[i] = a[i]
    return v


@always_inline
def _store(v: _V) -> SoilVector:
    var a = SoilVector(fill=0.0)
    comptime for i in range(6):
        a[i] = v[i]
    return a


@always_inline
def _vdot(a: _V, b: _V) -> Float64:
    # As _dot: ((0 + t0) + t1) + t2 with t_i = a_i b_i + (2 a_{i+3}) b_{i+3}.
    var products = (a * _DOT_WEIGHTS) * b
    var terms = products.slice[4]() + products.slice[4, offset=3]()
    return ((0.0 + terms[0]) + terms[1]) + terms[2]


@always_inline
def _vdeviator(a: _V) -> _V:
    var mean = (a[0] + a[1] + a[2]) / 3.0
    # Subtracting +0.0 leaves the shear lanes bitwise unchanged.
    return a - _V(mean, mean, mean, 0.0, 0.0, 0.0, 0.0, 0.0)


@always_inline
def _vequivalent(a: _V) -> Float64:
    return sqrt(1.5 * _vdot(a, a))


@always_inline
def _surface_normal(offset: _V) -> _V:
    var length = sqrt(_vdot(offset, offset))
    if length == 0.0:
        # OpenSees Vector::operator/= uses this value for a zero divisor.
        return _V(1.0e200)
    return offset / _V(length)


@always_inline
def _vyield(row: _V, deviator: _V) -> Float64:
    var offset = deviator + row * -1.0
    var size = row[_SIZE]
    return 1.5 * _vdot(offset, offset) - size * size


@always_inline
def _with_center(row: _V, center: _V) -> _V:
    return _CENTER_LANES.select(center, row)


@always_inline
def _tensor(deviator: _V, mean: Float64) -> SoilTensor:
    # As SoilTensor(deviator, mean). Adding -0.0 leaves the shear lanes bitwise unchanged.
    var stress = _vdeviator(deviator)
    var vector = stress + _V(mean, mean, mean, -0.0, -0.0, -0.0, -0.0, -0.0)
    return SoilTensor(deviator=_store(stress), mean=mean, vector=_store(vector))


def _row(surface: _Surface) -> _V:
    var row = _load(surface.center)
    row[_SIZE] = surface.size
    row[_MODULUS] = surface.modulus
    return row


struct PressureIndependMultiYieldState(Copyable, Movable):
    var shear: Float64
    var bulk: Float64
    var clay: Bool
    var clay_tangent: SoilTangent
    var stress_c: SoilTensor
    var stress_t: SoilTensor
    var strain_c: SoilVector
    var strain_t: SoilVector
    var _plastic_initialized: Bool
    var _active_c: Int
    var _active_t: Int
    var _surface_count: Int
    # Committed surface rows [0, count), then trial rows [count, 2 count). Row 0 is a sentinel.
    var _rows: List[_V]
    # The two banks agree above this index.
    var _last_changed_surface: Int

    def __init__(out self, material: PressureIndependMultiYieldDef):
        self.shear = material.shear
        self.bulk = material.bulk
        self.clay = material.clay
        self.clay_tangent = SoilTangent(fill=0.0)
        self.stress_c = SoilTensor()
        self.stress_t = self.stress_c
        self.strain_c = SoilVector(fill=0.0)
        self.strain_t = self.strain_c
        self._plastic_initialized = False
        self._active_c = 0
        self._active_t = 0
        self._surface_count = len(material.surfaces)
        self._rows = List[_V](capacity=2 * self._surface_count)
        for _ in range(2):
            for i in range(self._surface_count):
                self._rows.append(_row(material.surfaces[i]))
        self._last_changed_surface = 0

    def _set_committed_surfaces(mut self, surfaces: List[_Surface]):
        if len(surfaces) != self._surface_count:
            abort("PressureIndependMultiYield: surface count changed")
        for i in range(self._surface_count):
            self._rows[i] = _row(surfaces[i])
        self._last_changed_surface = self._surface_count - 1

    def update_clay_parameter(
        mut self, mut material: PressureIndependMultiYieldDef, name: String, value: Float64
    ):
        if name == "G":
            self.shear = value
        elif name == "K":
            self.bulk = value
        elif name == "cohesion":
            material.cohesion = value
        else:
            abort("unknown MultiYieldSurfaceClay parameter")
        var updated = PressureIndependMultiYieldDef(
            material.density,
            self.shear,
            self.bulk,
            material.cohesion,
            material.peak_shear_strain,
            material.friction_angle,
            material.reference_pressure,
            material.pressure_exponent,
            self._surface_count - 1,
            [],
            True,
        )
        material.residual_pressure = updated.residual_pressure
        self._set_committed_surfaces(updated.surfaces)

    def update_strength(
        mut self, mut material: PressureIndependMultiYieldDef, friction: Bool, value: Float64
    ):
        if friction:
            material.friction_angle = value
        else:
            material.cohesion = value
        # A strength update always regenerates the automatic committed surfaces,
        # including for materials constructed with a user reduction curve.
        material._build_automatic_surfaces(self._surface_count - 1, self.shear)
        self._set_committed_surfaces(material.surfaces)
        self._scale_surfaces(material)
        self._recenter_committed_surfaces()

    def _scale_surfaces(mut self, material: PressureIndependMultiYieldDef):
        if material.friction_angle > 0.0:
            var height = material.residual_pressure - self.stress_c.mean
            var scale = pow_nonneg(
                height / (material.reference_pressure + material.residual_pressure),
                material.pressure_exponent,
            )
            self.shear *= scale
            self.bulk *= scale
            for surface in range(1, self._surface_count):
                self._rows[surface][_SIZE] *= height
                self._rows[surface][_MODULUS] *= scale

    def _recenter_committed_surfaces(mut self):
        var stress = _load(self.stress_c.deviator)
        var equivalent_stress = _vequivalent(stress)
        for i in range(1, min(self._active_c + 1, self._surface_count - 1)):
            var row = self._rows[i]
            self._rows[i] = _with_center(row, stress * (1.0 - row[_SIZE] / equivalent_stress))

    def _initialize_plasticity(mut self, material: PressureIndependMultiYieldDef):
        self._plastic_initialized = True
        var stress = _load(self.stress_c.deviator)
        var failure = self._surface_count - 1
        self._last_changed_surface = failure
        if material.friction_angle > 0.0 and self.stress_c.mean > 0.0:
            self.stress_c = SoilTensor(self.stress_c.deviator, 0.0)
        self._scale_surfaces(material)
        var equivalent_stress = _vequivalent(stress)
        if equivalent_stress != 0.0:
            while self._active_c < failure:
                if _vyield(self._rows[self._active_c + 1], stress) <= 0.0:
                    break
                self._active_c += 1
            if self._active_c == failure:
                var size = self._rows[failure][_SIZE]
                var yield_value = _vyield(self._rows[failure], stress)
                if abs(yield_value) > _LOW:
                    var scaled_stress = stress * (size / sqrt(yield_value + size * size))
                    self.stress_c = SoilTensor(_store(scaled_stress), self.stress_c.mean)
            self._recenter_committed_surfaces()

    # Inlined so the strain reaches the kernel in a register. A 6-double argument goes through
    # the stack, and the kernel's wider reloads of it stall on store forwarding.
    @always_inline
    def set_trial_strain(
        mut self,
        material: PressureIndependMultiYieldDef,
        stage: Int,
        engineering_strain: SoilVector,
    ):
        self.strain_t = engineering_strain
        self._set_trial_strain(material, stage, _load(engineering_strain))

    def _set_trial_strain(
        mut self, material: PressureIndependMultiYieldDef, stage: Int, engineering_strain: _V
    ):
        var plastic_stage = material.clay or stage == 1
        if plastic_stage and not self._plastic_initialized:
            self._initialize_plasticity(material)
        if not plastic_stage:
            var elastic_increment = _add_scaled(_store(engineering_strain), self.strain_c, -1.0)
            for i in range(3, 6):
                elastic_increment[i] *= 0.5
            self.stress_t = self.stress_c.elastic_stress_increment(
                SoilTensor(elastic_increment), self.shear, self.bulk, 1.0
            )
            return
        var strain_increment = engineering_strain + _load(self.strain_c) * -1.0
        strain_increment = strain_increment * _V(1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0)
        var rate_mean = (strain_increment[0] + strain_increment[1] + strain_increment[2]) / 3.0
        var shear_increment = _vdeviator(strain_increment)
        if material.clay:
            self.clay_tangent = clay_predictor_tangent(self.shear)
        var pressure = self.stress_c.mean + self.bulk * (3.0 * rate_mean)
        var stress = _load(self.stress_c.deviator)
        var elastic = 2.0 * self.shear
        var count = self._surface_count
        for i in range(1, self._last_changed_surface + 1):
            self._rows[count + i] = self._rows[i]
        self._last_changed_surface = 0
        self._active_t = self._active_c
        var prediction = _vdeviator(stress + shear_increment * elastic)
        if self._active_t > 0:
            var active = self._rows[count + self._active_t]
            var normal = _surface_normal(stress + active * -1.0)
            if _vdot(prediction + stress * -1.0, normal) < 0.0:
                self._last_changed_surface = self._active_t - 1
                var active_offset = active + stress * -1.0
                for i in range(1, self._active_t):
                    var row = self._rows[count + i]
                    self._rows[count + i] = _with_center(
                        row, stress + active_offset * (row[_SIZE] / active[_SIZE])
                    )
                self._active_t = 0
        if not material.clay and _vdot(strain_increment, strain_increment) == 0.0:
            self.stress_t = _tensor(prediction, pressure)
            return
        var failure = count - 1
        var modulus = elastic
        if self._active_t > 0:
            var plastic = self._rows[count + self._active_t][_MODULUS]
            modulus = elastic * plastic / (elastic + plastic)
        var surface_spacing = self._rows[count + failure][_SIZE] / Float64(failure)
        var stress_increment = _vdeviator(shear_increment * modulus)
        var crossings = (
            3.0
            * sqrt(1.0 / 3.0)
            * sqrt(_vdot(stress_increment, stress_increment))
            / sqrt(2.0)
            / surface_spacing
        )
        # Clay explicitly overwrites the computed subdivision count in OpenSees.
        var subdivisions = 1 if material.clay else min(failure, Int(crossings) + 1)
        var increment = _vdeviator(strain_increment * (1.0 / Float64(subdivisions)))
        for _ in range(subdivisions):
            if material.clay:
                self.clay_tangent = clay_predictor_tangent(self.shear)
            stress = _vdeviator(stress + increment * elastic)
            if self._active_t == 0:
                if _vyield(self._rows[count + 1], stress) <= 0.0:
                    continue
                self._active_t = 1
            stress = self._correct_stress(stress, failure, material.clay)
            if self._active_t < failure:
                self._translate_surface(stress)
        if material.clay:
            clay_total_tangent(self.clay_tangent, self.bulk)
        self.stress_t = _tensor(stress, pressure)

    def _correct_stress(mut self, prediction: _V, failure: Int, clay: Bool) -> _V:
        var stress = prediction
        var crossed = False
        var elastic = 2.0 * self.shear
        var count = self._surface_count
        while True:
            var surface = self._rows[count + self._active_t]
            var size = surface[_SIZE]
            var surface_modulus = surface[_MODULUS]
            var offset = stress + surface * -1.0
            var contact = _vdeviator(surface + offset * (size / _vequivalent(offset)))
            var contact_offset = contact + surface * -1.0
            var normal = _surface_normal(contact_offset)
            var difference = stress + contact * -1.0
            var loading = _vdot(normal, difference) / (elastic + surface_modulus)
            var crossing_factor = 1.0
            if crossed:
                var previous_modulus = self._rows[count + self._active_t - 1][_MODULUS]
                crossing_factor = (previous_modulus - surface_modulus) / previous_modulus
                loading *= crossing_factor
            if clay:
                clay_correction_tangent(
                    self.clay_tangent,
                    _store(offset),
                    _store(contact_offset),
                    _store(difference),
                    _store(normal),
                    size,
                    elastic,
                    surface_modulus,
                    crossing_factor,
                    loading,
                )
            stress = _vdeviator(stress + normal * (-elastic * loading))

            var yield_value = _vyield(surface, stress)
            if self._active_t == failure:
                if abs(yield_value) > _LOW:
                    stress = _vdeviator(stress * (size / sqrt(yield_value + size * size)))
                break
            while yield_value < 0.0:
                var magnitude = sqrt(size * size + yield_value)
                var correction = max(1.0e-13, (size - magnitude) / magnitude)
                stress = _vdeviator(stress + (stress + surface * -1.0) * correction)
                yield_value = _vyield(surface, stress)
            if _vyield(self._rows[count + self._active_t + 1], stress) <= 0.0:
                break
            self._active_t += 1
            crossed = True
        return stress

    def _translate_surface(mut self, stress: _V):
        var count = self._surface_count
        var surface = self._rows[count + self._active_t]
        var outer = self._rows[count + self._active_t + 1]
        var size = surface[_SIZE]
        var outer_size = outer[_SIZE]
        var offset = stress + surface * -1.0
        var centers = surface + outer * -1.0
        var offset_sq = _vdot(offset, offset)
        var projection = _positive_root(
            offset_sq,
            2.0 * _vdot(offset, centers),
            _vdot(centers, centers) - (2.0 / 3.0) * outer_size * outer_size,
        )
        if projection < 1.0 - _LOW:
            abort("PressureIndependMultiYield: outer surface projection < 1")
        if abs(projection - 1.0) < _LOW:
            projection = 1.0
        var ratio = size / outer_size
        var projected = (surface + offset * projection) * (1.0 - ratio)
        var direction = _vdeviator(projected + (surface + outer * -ratio) * -1.0)
        var a = _vdot(direction, direction)
        if sqrt(a) < _LOW:
            return
        var b = -2.0 * _vdot(offset, direction)
        if abs(b) < _LOW:
            b = 0.0
        var c = offset_sq - (2.0 / 3.0) * size * size
        if abs(c) < _LOW or abs(c) / offset_sq < _LOW:
            return
        if self.clay and abs(c) < 1.0e-12:
            c = 0.0
        if not self.clay and abs(b) < 1.0e-10 and abs(c) < 1.0e-10:
            return
        if b > 0.0 or c < 0.0:
            abort("PressureIndependMultiYield: invalid active surface motion")
        self._rows[count + self._active_t] = _with_center(
            surface, surface + direction * _positive_root(a, b, c)
        )
        self._last_changed_surface = max(self._last_changed_surface, self._active_t)

    def _form_tangent[plastic: Bool](self, coefficient: Float64, offset: _V) -> SoilTangent:
        var tangent = SoilTangent(fill=0.0)
        comptime for i in range(6):
            comptime for j in range(6):
                var value = 0.0
                comptime if plastic:
                    # OpenSees adds the elastic terms to the plastic correction in order.
                    value = -coefficient * offset[i] * offset[j]
                comptime if i == j:
                    value += self.shear
                    comptime if i < 3:
                        value += self.shear
                comptime if i < 3 and j < 3:
                    value += self.bulk - 2.0 * self.shear / 3.0
                tangent[6 * i + j] = value
        return tangent

    def initial_tangent(self) -> SoilTangent:
        return self._form_tangent[False](0.0, _V(0.0))

    def tangent(mut self, material: PressureIndependMultiYieldDef, stage: Int) -> SoilTangent:
        if material.clay:
            return self.clay_tangent
        if stage == 1 and not self._plastic_initialized:
            self._initialize_plasticity(material)
        if stage != 1 or self._active_t <= 0:
            return self.initial_tangent()
        var surface = self._rows[self._surface_count + self._active_t]
        var size = surface[_SIZE]
        var offset = _load(self.stress_t.deviator) + surface * -1.0
        var coefficient = (
            6.0 * self.shear * self.shear / (2.0 * self.shear + surface[_MODULUS]) / size / size
        )
        return self._form_tangent[True](coefficient, offset)

    def commit(mut self, stage: Int):
        self.stress_c = self.stress_t
        self.strain_c = self.strain_t
        if self.clay or stage == 1:
            self._active_c = self._active_t
            var count = self._surface_count
            for i in range(1, self._last_changed_surface + 1):
                self._rows[i] = self._rows[count + i]
            self._last_changed_surface = 0

    def committed_stress_ratio(self, stage: Int) -> Float64:
        if stage != 1 and not self.clay:
            return 0.0
        return _equivalent(self.stress_c.deviator) / self._rows[self._surface_count - 1][_SIZE]
