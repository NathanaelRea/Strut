from std.collections import Array
from std.math import abs, atan, atan2, cos, exp, pow, sin, sqrt
from std.os import abort

# Plane-strain SDM-UC uses compression-positive normal stress and half the
# engineering shear increment. Stress ratios are resolved in the stress plane.
comptime StressDensityVector = SIMD[DType.float64, 4]
comptime _Pair = SIMD[DType.float64, 2]
comptime _PI = 3.141592654
comptime _REFERENCE_PRESSURE = 98.1
comptime _ZERO = StressDensityVector(0.0)


@fieldwise_init
struct StressDensityParameters(ImplicitlyCopyable, Movable):
    var void_ratio: Float64
    var coefficient: Float64
    var pressure_exponent: Float64
    var poisson: Float64
    var failure_slope: Float64
    var failure_intercept: Float64
    var maximum_slope: Float64
    var maximum_intercept: Float64
    var minimum_slope: Float64
    var minimum_intercept: Float64
    var decay: Float64
    var initial_dilatancy: Float64
    var cyclic_dilatancy: Float64
    var dilatancy_strain: Float64
    var critical_ratio: Float64
    var atmosphere: Float64
    var steady_state_voids: SIMD[DType.float64, 8]
    var upper_void_ratio: Float64
    var first_pressure: Float64

    def steady_state(self, pressure: Float64) -> Float64:
        if pressure > 5000.0:
            abort("stressDensity pressure outside the SDM-UC steady-state curve")
        var pressures = SIMD[DType.float64, 8](
            self.first_pressure, 10.0, 30.0, 50.0, 100.0, 200.0, 400.0, 5000.0
        )
        var upper = self.upper_void_ratio - 0.001
        var low = 0.0
        for i in range(8):
            var high = pressures[i]
            var next = self.steady_state_voids[i] if i < 7 else (
                self.steady_state_voids[6]
                - 23.0 * (self.steady_state_voids[5] - self.steady_state_voids[6])
            )
            if pressure <= high:
                return next + (high - pressure) * (upper - next) / (high - low)
            low = high
            upper = next
        return upper


def stress_density_parameters(values: Array[Float64, 26]) -> StressDensityParameters:
    var steady = SIMD[DType.float64, 8](0.0)
    for i in range(7):
        steady[i] = values[i + 17]
    return StressDensityParameters(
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
        values[15],
        values[16],
        steady,
        values[24],
        values[25],
    )


@fieldwise_init
struct _Elasticity(ImplicitlyCopyable, Movable):
    var diagonal: Float64
    var off_diagonal: Float64
    var shear: Float64

    def stress(self, strain: StressDensityVector) -> StressDensityVector:
        return StressDensityVector(
            self.diagonal * strain[0] + self.off_diagonal * strain[1],
            self.off_diagonal * strain[0] + self.diagonal * strain[1],
            self.shear * strain[2],
            0.0,
        )


def _length(v: _Pair) -> Float64:
    return sqrt(v[0] * v[0] + v[1] * v[1])


def _angle(point: _Pair) -> Float64:
    var x = point[0]
    var y = point[1]
    if y == 0.0:
        return 0.0
    var a: Float64
    if abs(x) < 1e-20 or (abs(x) != 0.0 and abs(y / x) > 1000.0):
        a = (y / abs(y)) * _PI / 2.0
    else:
        a = atan(y / x)
        if x < 0.0:
            a += _PI
    return a + 2.0 * _PI if a < 0.0 else a


def _conjugate(point: _Pair, direction: _Pair, radius: Float64) -> _Pair:
    # The outer surface center is zero in the plane-strain SDM-UC caller.
    var x = point[0]
    var y = point[1]
    var dx = direction[0]
    var dy = direction[1]
    if abs(dx) > 1e-20 and abs(dy / dx) <= 1e5:
        var slope = dy / dx
        var a = 1.0 + slope * slope
        var b = slope * y - slope * slope * x
        var c = (slope * x) * (slope * x) - 2.0 * slope * x * y + y * y - radius * radius
        var d = b * b - a * c
        if d < 0.0:
            abort("stressDensity cannot find the SDM-UC conjugate point")
        var root = sqrt(d)
        var cx = (-b + root) / a
        var cy = slope * (cx - x) + y
        if dx * (cx - x) + dy * (cy - y) <= 0.0:
            cx = (-b - root) / a
            cy = slope * (cx - x) + y
        return _Pair(cx, cy)

    if abs(dy) <= 1e-20:
        abort("stressDensity SDM-UC conjugate direction is zero")
    var d = radius * radius - x * x
    if d < 0.0:
        abort("stressDensity cannot find the SDM-UC vertical conjugate point")
    var cy = sqrt(d)
    return _Pair(x, -cy if dy < 0.0 else cy)


@fieldwise_init
struct _LoadingHistory(ImplicitlyCopyable, Movable):
    var branch: Int
    var radius: Float64
    var shear_strain: Float64
    var cumulative_scale: Float64
    var maximum_shear_strain: Float64
    var cycle_strain: Float64
    var reference_density: Float64
    var plastic_shear_strain: Float64

    def reset_cycle(mut self):
        if self.cycle_strain > self.maximum_shear_strain:
            self.maximum_shear_strain = self.cycle_strain
            self.cumulative_scale = (self.maximum_shear_strain - 0.020) / 0.06
        self.cumulative_scale = min(self.cumulative_scale, 1.0)
        self.shear_strain = 0.0
        self.cycle_strain = 0.0
        self.plastic_shear_strain = 0.0


struct _SurfaceCoordinates(ImplicitlyCopyable, Movable):
    var x: SIMD[DType.float64, 32]
    var y: SIMD[DType.float64, 32]

    def __init__(out self):
        self.x = SIMD[DType.float64, 32](0.0)
        self.y = SIMD[DType.float64, 32](0.0)

    def __getitem__(self, index: Int) -> _Pair:
        return _Pair(self.x[index], self.y[index])

    def __setitem__(mut self, index: Int, value: _Pair):
        self.x[index] = value[0]
        self.y[index] = value[1]


struct _Surfaces(ImplicitlyCopyable, Movable):
    var reversal: _SurfaceCoordinates
    var center: _SurfaceCoordinates

    def __init__(out self):
        self.reversal = _SurfaceCoordinates()
        self.center = _SurfaceCoordinates()

    def clear_from(mut self, index: Int):
        for i in range(index, 21):
            self.reversal[i] = _Pair(0.0)
            self.center[i] = _Pair(0.0)


def _inner_center(old_center: _Pair, old_point: _Pair, stress: _Pair) -> _Pair:
    var dx = old_point[0] - old_center[0]
    var dy = old_point[1] - old_center[1]
    if abs(dx) <= 1e-20:
        var cy = 0.5 * (old_point[1] + stress[1])
        if abs(old_point[1] - stress[1]) > 1e-5:
            var gap = old_center[0] - stress[0]
            cy += 0.5 * gap * gap / (stress[1] - old_point[1])
        return _Pair(old_center[0], cy)
    var a3 = old_point[0] - stress[0]
    var a4 = old_point[1] - stress[1]
    var den = dx * a3 + dy * a4
    if den == 0.0:
        return old_center
    var c = 0.5 * dx * (
        old_point[0] * old_point[0]
        + old_point[1] * old_point[1]
        - stress[0] * stress[0]
        - stress[1] * stress[1]
    ) + a4 * (old_center[0] * old_point[1] - old_center[1] * old_point[0])
    var cx = c / den
    return _Pair(cx, dy / dx * (cx - old_center[0]) + old_center[1])


def _store_reversal(
    mut reversal_strains: _SurfaceCoordinates,
    history: _LoadingHistory,
    branch: Int,
):
    if history.shear_strain > reversal_strains[branch][0]:
        reversal_strains[branch] = _Pair(history.shear_strain, history.plastic_shear_strain)
    for i in range(branch + 1, 21):
        reversal_strains[i] = _Pair(0.0)


def _backbone(
    stress: _Pair,
    predicted: _Pair,
    mut history: _LoadingHistory,
    mut surfaces: _Surfaces,
    mut reversal_strains: _SurfaceCoordinates,
):
    var radius = _length(stress - surfaces.center[1])
    history.radius = radius
    if _length(predicted - surfaces.center[1]) >= radius:
        history.branch = 1
        surfaces.reversal[1] = _Pair(0.0)
        return
    history.branch = 2
    for i in range(2, 21):
        surfaces.reversal[i] = _Pair(0.0)
    # hsf clears the current and inner surfaces before this branch.
    surfaces.reversal[1] = stress
    history.radius = 0.0
    _store_reversal(reversal_strains, history, 1)


def _update_surfaces(
    stress: _Pair,
    predicted: _Pair,
    mut history: _LoadingHistory,
    mut surfaces: _Surfaces,
    mut reversal_strains: _SurfaceCoordinates,
) -> _Pair:
    var branch = history.branch
    surfaces.clear_from(branch)
    if branch == 1:
        _backbone(stress, predicted, history, surfaces, reversal_strains)
        return _Pair(0.0)
    var center = _Pair(0.0)
    while branch < 21:
        var outer_center = surfaces.center[branch - 1]
        var outer_point = surfaces.reversal[branch - 1]
        if _length(stress - outer_center) > _length(outer_point - outer_center):
            if branch == 2:
                _backbone(stress, predicted, history, surfaces, reversal_strains)
                return center
            branch -= 1
            history.branch = branch
            continue
        center = _inner_center(outer_center, outer_point, stress)
        var radius = _length(center - stress)
        history.radius = radius
        if _length(predicted - center) < radius:
            history.branch = branch + 1
            surfaces.clear_from(branch + 1)
            surfaces.reversal[branch] = stress
            surfaces.center[branch] = center
            history.radius = radius if history.branch == 21 else 0.0
            _store_reversal(reversal_strains, history, branch)
            return center
        break

    # A continued increment outside the previous surface removes nested
    # reversal points until it returns to the loading surface.
    while branch > 1:
        var outer_center = surfaces.center[branch - 1]
        var radius = _length(surfaces.reversal[branch - 1] - outer_center)
        if _length(stress - outer_center) < radius:
            if branch == 21:
                history.radius = radius
            return center
        history.radius = radius
        branch -= 1
        history.branch = branch
        if branch == 20:
            history.shear_strain = 0.0
        surfaces.clear_from(branch)
        if branch == 1:
            _backbone(stress, predicted, history, surfaces, reversal_strains)
    return center


@fieldwise_init
struct _PlasticChange(ImplicitlyCopyable, Movable):
    var stress: StressDensityVector
    var strain: StressDensityVector


def _solve_direction(
    increment: StressDensityVector,
    total_direction: _Pair,
    elasticity: _Elasticity,
    stress: _Pair,
    pressure: Float64,
    failure: Float64,
    hardening: Float64,
    dilatancy: Float64,
    start_angle: Float64,
    elastic_angle: Float64,
    plastic_angle: Float64,
    pressure_slope: Float64,
    critical_ratio: Float64,
    bounding_branch: Bool,
) -> _PlasticChange:
    if critical_ratio < 0.15:
        var normal = hardening * total_direction[0]
        return _PlasticChange(
            StressDensityVector(-normal, normal, hardening * total_direction[1], 0.0),
            _ZERO,
        )

    var angle_difference = abs(elastic_angle - plastic_angle)
    var angle_distance = angle_difference
    var first_angle = min(elastic_angle, plastic_angle)
    if angle_difference > _PI:
        angle_distance = 2.0 * _PI - angle_difference
        first_angle = max(elastic_angle, plastic_angle)
    var samples = max(Int((angle_distance / _PI) * 180.0), 1)
    var best_angle = (elastic_angle + plastic_angle) / 2.0
    var best_coarse = 2.0 * _PI
    var best = 2.0 * _PI
    var result = _PlasticChange(_ZERO, _ZERO)
    var radial_stress = _length(stress) / pressure
    for refinement in range(2):
        var count = samples if refinement == 0 else 10
        for i in range(count):
            var angle: Float64
            var degree = (1.0 / 180.0) * _PI
            if refinement == 0:
                angle = first_angle + degree / 5.0 + (Float64(i) / 180.0) * _PI
                if samples == 1 and angle_difference < _PI:
                    angle = (elastic_angle + plastic_angle) / 2.0
            else:
                angle = max(best_angle - degree + Float64(i + 1) * degree / 5.0, 0.0)
            if angle > 2.0 * _PI:
                angle -= 2.0 * _PI
            var x = failure * pressure * cos(angle)
            var y = failure * pressure * sin(angle)
            var projection: Float64
            if abs(x) < 1e-5:
                projection = (y / abs(y)) * _PI / 2.0
            else:
                projection = atan(y / x)
                if x < 0.0:
                    projection += _PI
            if projection < 0.0:
                projection += 2.0 * _PI
            var difference = abs(angle - start_angle)
            if difference > _PI:
                difference = 2.0 * _PI - difference
            var radial = radial_stress * cos(difference)
            var q = sqrt(x * x + y * y)
            var volume_flow = 0.0 if bounding_branch else dilatancy - radial
            var flow = StressDensityVector(
                0.500 * volume_flow - 0.5 * x / q,
                0.500 * volume_flow + 0.5 * x / q,
                0.5 * y / q,
                0.0,
            )
            var a = 0.5 * (pressure_slope - x / q)
            var b = 0.5 * (pressure_slope + x / q)
            var grad = StressDensityVector(
                a * elasticity.diagonal + b * elasticity.off_diagonal,
                a * elasticity.off_diagonal + b * elasticity.diagonal,
                (y / q) * elasticity.shear,
                0.0,
            )
            var multiplier = (
                grad[0] * increment[0] + grad[1] * increment[1] + grad[2] * increment[2]
            ) / (grad[0] * flow[0] + grad[1] * flow[1] + grad[2] * flow[2] + hardening)
            if multiplier < 0.0:
                continue
            var plastic = multiplier * flow
            var ds = elasticity.stress(increment - plastic)
            var p_next = pressure + 0.5 * (ds[1] + ds[0])
            var origin = stress / pressure
            var destination = _Pair(stress[0] + 0.5 * (ds[1] - ds[0]), stress[1] + ds[2]) / p_next
            var conjugate = _angle(_conjugate(origin, destination - origin, failure))
            var error = abs(projection - conjugate)
            if error > _PI:
                error = 2.0 * _PI - error
            if refinement == 0:
                if error < best_coarse:
                    best_coarse = error
                    best_angle = projection
                elif error > best_coarse:
                    break
            elif error <= best:
                best = error
                result = _PlasticChange(ds, plastic)
    return result


def _cyclic_dilatancy(
    parameters: StressDensityParameters, history: _LoadingHistory
) -> Tuple[Float64, Float64]:
    if history.branch != 1 or history.maximum_shear_strain >= 1e-5:
        return (parameters.cyclic_dilatancy, 2.0)
    var eta = history.shear_strain
    if eta <= 0.0001:
        return (0.05, 1.0)
    if eta < 0.0011:
        return (0.05 + (eta - 0.0001) / 0.001 * parameters.initial_dilatancy, 1.0)
    return (parameters.initial_dilatancy, 1.0)


def _mean(stress: StressDensityVector) -> Float64:
    return 0.5 * (stress[0] + stress[1])


def _limit_stress(mut stress: StressDensityVector, failure: Float64) -> Bool:
    var pressure = _mean(stress)
    var normal = (stress[1] - stress[0]) / 2.0
    var q = sqrt(normal * normal + stress[2] * stress[2])
    var tension = stress[0] < 1e-11 or stress[1] < 1e-11
    if abs(q / pressure) > failure * (1.0 - 1e-10):
        var fraction = failure * (1.0 - 0.0005) * pressure / q
        stress[0] = abs(pressure - fraction * normal)
        stress[1] = abs(pressure + fraction * normal)
        stress[2] = fraction * stress[2]
    return tension


struct StressDensityState(ImplicitlyCopyable, Movable):
    var parameters: StressDensityParameters
    var stage: Int
    var iteration: Int
    var current_strain: StressDensityVector
    var current_stress: StressDensityVector
    var trial_strain: StressDensityVector
    var trial_stress: StressDensityVector
    var tangent: _Elasticity

    var history: _LoadingHistory
    var surfaces: _Surfaces
    var reversal_strains: _SurfaceCoordinates
    var snapshot_history: _LoadingHistory
    var snapshot_surfaces: _Surfaces
    var snapshot_increment: StressDensityVector
    var stored_coefficient: Float64
    var has_committed_pressure: Bool

    def __init__(out self, definition: StressDensityParameters):
        self.parameters = definition
        self.stage = 0
        self.iteration = 1
        self.current_stress = _ZERO
        self.trial_stress = _ZERO
        self.current_strain = _ZERO
        self.trial_strain = _ZERO
        self.history = _LoadingHistory(1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.surfaces = _Surfaces()
        self.reversal_strains = _SurfaceCoordinates()
        self.snapshot_history = self.history
        self.snapshot_surfaces = self.surfaces
        self.snapshot_increment = _ZERO
        self.stored_coefficient = 0.0
        self.has_committed_pressure = False
        self.tangent = _Elasticity(0.0, 0.0, 0.0)
        self._refresh_tangent(definition.atmosphere)

    def _refresh_tangent(mut self, pressure: Float64):
        ref p = self.parameters
        var nu = p.poisson
        var exponent = p.pressure_exponent
        if p.critical_ratio > 0.15 and self.history.maximum_shear_strain > 0.02:
            exponent += (0.85 - exponent) * min(self.history.maximum_shear_strain / 0.05, 1.0)
        var actual_pressure = pressure if self.has_committed_pressure else p.atmosphere
        var shear = (
            p.coefficient
            * p.atmosphere
            * (2.17 - p.void_ratio)
            * (2.17 - p.void_ratio)
            / (1.0 + p.void_ratio)
            * pow(actual_pressure / p.atmosphere, exponent)
        )
        var bulk = 2.0 * shear * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))
        self.tangent = _Elasticity(bulk + 4.0 * shear / 3.0, bulk - 2.0 * shear / 3.0, shear)

    def set_trial(mut self, strain: StressDensityVector):
        self.trial_strain = strain
        var delta = strain - self.current_strain
        if self.stage != 1:
            self.trial_stress = self.current_stress + self.tangent.stress(delta)
            return
        var increment = StressDensityVector(-delta[0], -delta[1], delta[2] / 2.0, 0.0)
        if self.iteration <= 3:
            self.snapshot_increment = increment
            self.snapshot_history = self.history
            self.snapshot_surfaces = self.surfaces
            if self.iteration == 3 and (
                abs(increment[0]) < 1e-10
                and abs(increment[1]) < 1e-10
                and abs(increment[2]) < 1e-10
            ):
                self.trial_stress = self.current_stress + self.tangent.stress(delta)
                return
        else:
            increment = self.snapshot_increment
            self.history = self.snapshot_history
        var stress = StressDensityVector(
            -self.current_stress[0], -self.current_stress[1], self.current_stress[2], 0.0
        )
        if abs(increment[0]) >= 1e-10 or abs(increment[1]) >= 1e-10 or abs(increment[2]) >= 1e-10:
            stress = self._integrate(stress, increment)
        self.trial_stress = StressDensityVector(-stress[0], -stress[1], stress[2], 0.0)
        self.iteration += 1
        self._refresh_tangent(_mean(stress))

    def commit(mut self):
        self.current_stress = self.trial_stress
        self.current_strain = self.trial_strain
        self.has_committed_pressure = True
        self._refresh_tangent(-_mean(self.current_stress))
        self.iteration = 1

    def _integrate(
        mut self, stress_in: StressDensityVector, increment: StressDensityVector
    ) -> StressDensityVector:
        var stress = stress_in
        var total_direction = _Pair(increment[1] - increment[0], 2.0 * increment[2])
        var count = max(1, Int(_length(total_direction) / 0.0001))
        if count > 1000:
            abort("stressDensity strain increment requires more than 1000 SDM-UC substeps")
        var step = increment / Float64(count)
        var direction = _Pair(step[1] - step[0], 2.0 * step[2])
        var history = self.history
        var surfaces = self.snapshot_surfaces
        ref strains = self.reversal_strains
        ref p = self.parameters
        if self.stored_coefficient > 1e-5:
            p.coefficient = self.stored_coefficient
        var porosity = p.void_ratio / (1.0 + p.void_ratio)
        var void_ratio = porosity / (1.0 - porosity)
        var cyclic_factor = 1.0
        if history.branch > 1 and history.shear_strain < 0.003:
            cyclic_factor = 2.0 if history.shear_strain <= 0.001 else (
                2.0 - (history.shear_strain - 0.001) / 0.002
            )

        var initial_dilatancy = _cyclic_dilatancy(p, history)
        var dilatancy = initial_dilatancy[0]
        var strain_factor = initial_dilatancy[1]
        if history.branch <= 20 and history.shear_strain < strains[history.branch][0]:
            if history.branch > 1:
                history.shear_strain = strains[history.branch][0]
            history.plastic_shear_strain = strains[history.branch][1]
        var tension = False
        var previous = stress
        for _ in range(count):
            var pressure = _mean(stress)
            var exponent = p.pressure_exponent
            if p.critical_ratio > 0.15 and history.maximum_shear_strain > 0.02:
                if history.cumulative_scale > 0.0:
                    var degradation = min(1.0 / history.reference_density, 0.5)
                    if history.cumulative_scale == 1.0:
                        degradation /= history.reference_density
                    if self.iteration != 1:
                        p.coefficient = self.stored_coefficient - (
                            degradation * history.cumulative_scale * self.stored_coefficient
                        )
                    history.cumulative_scale = 0.0
                exponent += (0.85 - exponent) * min(history.maximum_shear_strain / 0.05, 1.0)

            var shear = (
                (p.coefficient * _REFERENCE_PRESSURE)
                * (pow(2.17 - void_ratio, 2.0) / (1.0 + void_ratio))
                * pow(pressure / _REFERENCE_PRESSURE, exponent)
            )
            var young = 2.0 * shear * (1.0 + p.poisson)
            var elastic = _Elasticity(
                young * (1.0 - p.poisson) / ((1.0 + p.poisson) * (1.0 - 2.0 * p.poisson)),
                young * p.poisson / ((1.0 + p.poisson) * (1.0 - 2.0 * p.poisson)),
                2.0 * shear,
            )
            if pressure < 1e-11:
                stress[0] = 2.0
                stress[1] = 2.0
                pressure = _mean(stress)
            var density = (p.upper_void_ratio - void_ratio) / (
                p.upper_void_ratio - p.steady_state(pressure)
            )
            if history.reference_density == 0.0:
                history.reference_density = density
            var failure = p.failure_intercept * density + p.failure_slope
            var minimum = p.minimum_intercept * density + p.minimum_slope
            var maximum = p.maximum_intercept * density + p.maximum_slope
            _ = _limit_stress(stress, failure)
            pressure = _mean(stress)
            var deviator = _Pair(0.5 * (stress[1] - stress[0]), stress[2])
            var ratio = deviator / pressure
            var elastic_angle = _angle(_conjugate(ratio, direction, failure))
            var plastic_angle = _angle(_conjugate(_Pair(0.0), direction, failure))
            # The predictor uses only a fifth of the elastic stress increment.
            var predicted = _Pair(
                0.2 * (elastic.diagonal - elastic.off_diagonal) * direction[0] / 2.0,
                0.2 * elastic.shear * step[2],
            )
            var center = _Pair(0.0)
            var start_angle = 0.0
            if deviator[0] * deviator[0] + deviator[1] * deviator[1] > 1e-10:
                start_angle = atan2(deviator[1], deviator[0])
                center = _update_surfaces(
                    ratio, ratio + predicted / pressure, history, surfaces, strains
                )
            elif predicted[0] * predicted[0] + predicted[1] * predicted[1] >= 1e-10:
                start_angle = atan2(predicted[1], predicted[0])
                center = _update_surfaces(
                    ratio, ratio + predicted / pressure, history, surfaces, strains
                )
            else:
                history.radius = 0.0
            if start_angle < 0.0:
                start_angle += 2.0 * _PI
            if history.radius < 1e-5:
                history.reset_cycle()
                var cyclic = _cyclic_dilatancy(p, history)
                dilatancy = cyclic[0]
                strain_factor = cyclic[1]

            var slope: Float64
            var rr = history.radius * pressure
            if rr < 1e-10:
                slope = abs(surfaces.reversal[1][1])
                if (
                    p.critical_ratio > 0.15
                    and abs(deviator[1]) > 1e-10
                    and abs(increment[2]) > 1e-10
                ):
                    slope = -slope * (
                        (deviator[1] / abs(deviator[1])) * (increment[2] / abs(increment[2]))
                    )
            else:
                var relative = deviator
                if history.branch != 1:
                    relative -= center * pressure
                slope = (-deviator[0] * relative[0] - deviator[1] * relative[1]) / (rr * pressure)

            if history.branch == 1:
                history.cycle_strain = history.shear_strain
            else:
                dilatancy = p.cyclic_dilatancy
                strain_factor = 2.0
            var decay = history.plastic_shear_strain / (strain_factor * 0.01) * p.decay
            var plastic_modulus = minimum
            if (history.plastic_shear_strain / 0.01) * p.decay <= 20.0:
                plastic_modulus = (maximum - minimum) * exp(-decay) + minimum
            plastic_modulus -= (
                p.decay
                * (history.plastic_shear_strain / (strain_factor * 0.01))
                * (plastic_modulus - minimum)
            )
            var reduction = 1.0 - history.radius / failure
            var hardening = plastic_modulus * pressure * reduction * reduction
            if history.branch == 21:
                hardening = (
                    pressure
                    * 2.0
                    * history.radius
                    / strains[20][1 if p.critical_ratio > 0.15 else 0]
                )
            if hardening > maximum * pressure:
                hardening = maximum * pressure
            var rc = dilatancy + 2.0 / _PI * (p.critical_ratio - dilatancy) * atan(
                history.shear_strain / (p.dilatancy_strain * cyclic_factor)
            )
            var result = _solve_direction(
                step,
                total_direction,
                elastic,
                deviator,
                pressure,
                failure,
                hardening,
                rc,
                start_angle,
                elastic_angle,
                plastic_angle,
                slope,
                p.critical_ratio,
                history.branch == 21,
            )

            if stress[0] > 1e-11:
                previous[0] = stress[0]
            if stress[1] > 1e-11:
                previous[1] = stress[1]
            if stress[0] > 1e-11 and stress[1] > 1e-11:
                previous[2] = stress[2]
            stress += result.stress
            tension = _limit_stress(stress, failure)
            if tension:
                stress = previous
            var amplitude = sqrt(direction[0] * direction[0] + 4.0 * step[2] * step[2])
            history.shear_strain += amplitude
            history.cycle_strain += amplitude
            var plastic_direction = result.strain[1] - result.strain[0]
            history.plastic_shear_strain += sqrt(
                plastic_direction * plastic_direction + 4.0 * result.strain[2] * result.strain[2]
            )
        if not tension:
            self.history = history
            self.surfaces = surfaces
            self.stored_coefficient = p.coefficient
        return stress
