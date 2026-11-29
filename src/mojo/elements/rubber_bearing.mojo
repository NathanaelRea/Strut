from std.math import acos, exp, log, pow, sin, sqrt

comptime _PI = 3.14159
comptime _EPSILON = 2.220446049250313e-16
comptime _Shear = Array[Float64, 2]
comptime _ShearMatrix = Array[_Shear, 2]
comptime _BearingVector = Array[Float64, 12]


struct RubberBearingParameters(Copyable, Movable):
    var shear_modulus: Float64
    var bulk_modulus: Float64
    var inner_diameter: Float64
    var outer_diameter: Float64
    var shim_thickness: Float64
    var rubber_thickness: Float64
    var layers: Float64
    var cover: Float64
    var cavitation_parameter: Float64
    var damage_index: Float64
    var strength_degradation: Float64
    var yield_force: Float64
    var post_yield_ratio: Float64
    var damping: Float64
    var lead_density: Float64
    var lead_specific_heat: Float64
    var steel_conductivity: Float64
    var steel_diffusivity: Float64
    var cavitation: Bool
    var buckling: Bool
    var shear_variation: Bool
    var axial_variation: Bool
    var heating: Bool
    var lead_core: Bool
    var hdr: Bool
    var hdr_coefficients: Array[Float64, 10]

    def __init__(out self):
        self.shear_modulus = 0.0
        self.bulk_modulus = 0.0
        self.inner_diameter = 0.0
        self.outer_diameter = 0.0
        self.shim_thickness = 0.0
        self.rubber_thickness = 0.0
        self.layers = 0.0
        self.cover = 0.0
        self.cavitation_parameter = 10.0
        self.damage_index = 0.5
        self.strength_degradation = 1.0
        self.yield_force = 0.0
        self.post_yield_ratio = 0.0
        self.damping = 0.0
        self.lead_density = 11200.0
        self.lead_specific_heat = 130.0
        self.steel_conductivity = 50.0
        self.steel_diffusivity = 1.41e-5
        self.cavitation = False
        self.buckling = False
        self.shear_variation = False
        self.axial_variation = False
        self.heating = False
        self.lead_core = False
        self.hdr = False
        self.hdr_coefficients = Array[Float64, 10](fill=0)


@fieldwise_init
struct _HDRState(Copyable, Movable):
    var force: _Shear
    var max_shear: Float64
    var min_shear: Float64
    var scragging: Float64
    var mullins: Float64

    def __init__(out self):
        self = _HDRState(_Shear(fill=0), 0, 0, 0, 0)


struct RubberBearingHistory(Copyable, Movable):
    var parameters: RubberBearingParameters
    var initial_tangent: _BearingVector
    var axial_tangent: Float64
    var rubber_height: Float64
    var stack_height: Float64
    var radius_gyration: Float64
    var initial_elastic_shear: Float64
    var hysteretic_stiffness: Float64
    var elastic_shear: Float64
    var axial_stiffness: Float64
    var critical_buckling: Float64
    var current_buckling: Float64
    var least_buckling: Float64
    var buckling_displacement: Float64
    var cavitation_force: Float64
    var current_cavitation: Float64
    var cavitation_displacement: Float64
    var max_tension_displacement: Float64
    var yield_force: Float64
    var time: Float64
    var committed_time: Float64
    var temperature: Float64
    var committed_temperature: Float64
    var hdr: _HDRState
    var committed_hdr: _HDRState

    def __init__(out self, p: RubberBearingParameters):
        var inner = p.inner_diameter
        var outer = p.outer_diameter
        var covered_outer = outer + p.cover
        var area = (_PI / 4.0) * (covered_outer * covered_outer - inner * inner)
        var shape = (outer - inner) / (4.0 * p.rubber_thickness)
        if p.lead_core:
            shape = (outer * outer - inner * inner) / (4.0 * outer * p.rubber_thickness)
        self.rubber_height = p.layers * p.rubber_thickness
        self.stack_height = self.rubber_height + (p.layers - 1.0) * p.shim_thickness
        var hole_factor = 1.0
        if inner >= _EPSILON:
            var radius_ratio = outer / inner
            var difference = radius_ratio - 1.0
            hole_factor = (radius_ratio * radius_ratio + 1.0) / (difference * difference) + (
                (1.0 + radius_ratio) / ((1.0 - radius_ratio) * log(radius_ratio))
            )
        var compressive_modulus = 1.0 / (
            1.0 / (6.0 * p.shear_modulus * shape * shape * hole_factor)
            + (4.0 / 3.0) * (1.0 / p.bulk_modulus)
        )
        var inertia = (_PI / 64.0) * (pow(covered_outer, 4.0) - pow(inner, 4.0))
        self.radius_gyration = sqrt(inertia / area)
        self.axial_stiffness = area * compressive_modulus / self.rubber_height
        self.axial_tangent = self.axial_stiffness
        var adjusted_area = area * self.stack_height / self.rubber_height
        var adjusted_inertia = inertia * self.stack_height / self.rubber_height
        var rotational_modulus = compressive_modulus / 3.0
        var euler_load = (
            _PI
            * _PI
            * rotational_modulus
            * adjusted_inertia
            / (self.stack_height * self.stack_height)
        )
        self.critical_buckling = -sqrt(euler_load * p.shear_modulus * adjusted_area)
        self.current_buckling = self.critical_buckling
        self.least_buckling = self.critical_buckling
        self.buckling_displacement = self.critical_buckling / self.axial_stiffness
        self.cavitation_force = 3.0 * p.shear_modulus * area
        self.current_cavitation = self.cavitation_force
        self.cavitation_displacement = self.cavitation_force / self.axial_stiffness
        self.max_tension_displacement = self.cavitation_displacement
        self.initial_elastic_shear = p.shear_modulus * area / self.rubber_height
        self.elastic_shear = self.initial_elastic_shear
        self.hysteretic_stiffness = 0.0
        var shear = p.hdr_coefficients[0]
        if not p.hdr:
            self.hysteretic_stiffness = (1.0 / p.post_yield_ratio - 1.0) * self.elastic_shear
            shear = self.hysteretic_stiffness + self.elastic_shear
        var torsion = p.shear_modulus * (2.0 * adjusted_inertia) / self.stack_height
        var rotation = rotational_modulus * adjusted_inertia / self.stack_height
        self.initial_tangent = [
            self.axial_stiffness,
            shear,
            shear,
            torsion,
            rotation,
            rotation,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        self.yield_force = p.yield_force
        self.time = 0.0
        self.committed_time = 0.0
        self.temperature = 0.0
        self.committed_temperature = 0.0
        self.hdr = _HDRState()
        self.committed_hdr = _HDRState()
        self.parameters = p.copy()
        if p.cavitation_parameter < _EPSILON:
            self.parameters.cavitation_parameter = 0.0001

    def commit(mut self, displacement: _BearingVector, force: _BearingVector):
        ref p = self.parameters
        var shear = _norm(displacement[1], displacement[2])
        if p.axial_variation:
            var sway = shear / self.radius_gyration
            self.axial_stiffness = self.initial_tangent[0] * (
                1.0 / (1.0 + (3.0 / (_PI * _PI)) * sway * sway)
            )
            if shear > _EPSILON:
                self.cavitation_displacement = self.cavitation_force / self.axial_stiffness
        if p.cavitation and displacement[0] > self.max_tension_displacement:
            self.max_tension_displacement = displacement[0]
            var strain = (
                displacement[0] - self.cavitation_displacement
            ) / self.cavitation_displacement
            self.current_cavitation = self.cavitation_force * (
                1.0 - p.damage_index * (1.0 - exp(-p.strength_degradation * strain))
            )
        if p.buckling:
            var ratio = shear / p.outer_diameter
            var overlap = 0.2
            if ratio < 1.0:
                var angle = 2.0 * acos(ratio)
                overlap = max(0.2, (angle - sin(angle)) / _PI)
            self.current_buckling = self.critical_buckling * overlap
            self.least_buckling = max(self.least_buckling, self.current_buckling)
            self.buckling_displacement = self.current_buckling / self.axial_stiffness
        if p.shear_variation:
            var load_ratio = force[0] / self.current_buckling
            self.elastic_shear = self.initial_elastic_shear * (1.0 - load_ratio * load_ratio)
        if p.heating:
            self.committed_temperature = self.temperature
            self.yield_force = p.yield_force * exp(-0.0069 * self.committed_temperature)
        self.committed_time = self.time
        if p.hdr:
            self.committed_hdr = self.hdr.copy()


def _norm(first: Float64, second: Float64) -> Float64:
    return sqrt(first * first + second * second)


def _sign(value: Float64) -> Float64:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


def _lead_thermal_factor(time: Float64) -> Float64:
    if time < 0.6:
        var quarter = time / 4.0
        return 2.0 * sqrt(time / _PI) - (time / _PI) * (
            2.0 - quarter - pow(quarter, 2.0) - 3.75 * pow(quarter, 3.0)
        )
    return 8.0 / (3.0 * _PI) - (1.0 / (2.0 * sqrt(_PI * time))) * (
        1.0
        - 1.0 / (12.0 * time)
        + 1.0 / (6.0 * pow(4.0 * time, 2.0))
        - 1.0 / (12.0 * pow(4.0 * time, 3.0))
    )


def _lead_temperature(
    history: RubberBearingHistory, velocity: Float64, committed_z: _Shear, elapsed: Float64
) -> Float64:
    ref p = history.parameters
    var radius = p.inner_diameter / 2.0
    var time_scale = p.steel_diffusivity / pow(radius, 2.0)
    var time = time_scale * history.time
    var next_time = time_scale * (history.time + elapsed)
    var amount = (
        history.yield_force
        * velocity
        * _norm(committed_z[0], committed_z[1])
        / (_PI * pow(radius, 2.0))
    )
    var thermal_capacity = p.lead_density * p.lead_specific_heat * history.stack_height
    var temperature = history.committed_temperature
    var steel = 1.274 * ((p.layers - 1.0) * p.shim_thickness / radius)
    var conductivity = p.steel_conductivity / radius
    var first_loss = (
        conductivity
        * temperature
        * (1.0 / _lead_thermal_factor(time) + steel * pow(time, -1.0 / 3.0))
    )
    var first_step = max(0.0, elapsed / thermal_capacity * (amount - first_loss))
    var second_loss = (
        conductivity
        * (temperature + first_step)
        * (1.0 / _lead_thermal_factor(next_time) + steel * pow(next_time, -1.0 / 3.0))
    )
    var second_step = elapsed / thermal_capacity * (amount - second_loss)
    return temperature + 0.5 * (first_step + second_step)


def _update_rubber_shear(
    history: RubberBearingHistory,
    displacement: _BearingVector,
    committed: _BearingVector,
    velocity: _BearingVector,
    elapsed: Float64,
    committed_z: _Shear,
    mut z: _Shear,
    mut force: _BearingVector,
    mut tangent: _ShearMatrix,
) -> Bool:
    var du1 = displacement[1] - committed[1]
    var du2 = displacement[2] - committed[2]
    if _norm(du1, du2) == 0.0:
        return True
    var inverse_yield = 1.0 / (history.yield_force / history.hysteretic_stiffness)
    var tmp1 = 0.0
    var tmp2 = 0.0
    for iteration in range(100):
        tmp1 = 0.1 + 0.9 * _sign(z[0] * du1)
        tmp2 = 0.1 + 0.9 * _sign(z[1] * du2)
        var tmp3 = z[0] * du1 * tmp1 + z[1] * du2 * tmp2
        var f1 = z[0] - committed_z[0] - inverse_yield * (du1 - z[0] * tmp3)
        var f2 = z[1] - committed_z[1] - inverse_yield * (du2 - z[1] * tmp3)
        var a = 1.0 + inverse_yield * (2.0 * z[0] * du1 * tmp1 + z[1] * du2 * tmp2)
        var b = tmp2 * inverse_yield * z[0] * du2
        var c = tmp1 * inverse_yield * z[1] * du1
        var d = 1.0 + inverse_yield * (z[0] * du1 * tmp1 + 2.0 * z[1] * du2 * tmp2)
        if abs(a) <= _EPSILON or abs(d) <= _EPSILON:
            return False
        var first = (f1 * d - f2 * b) / (a * d - b * c)
        var second = (f1 * c - f2 * a) / (b * c - a * d)
        z[0] -= first
        z[1] -= second
        if iteration == 99:
            return False
        if not (_norm(first, second) >= 1e-8):
            break

    var ratio12 = du1 / du2 if du1 * du2 != 0.0 else 0.0
    var ratio21 = du2 / du1 if du1 * du2 != 0.0 else 0.0
    var first = z[0] * tmp1 + z[1] * tmp2 * ratio21
    var second = z[0] * tmp1 * ratio12 + z[1] * tmp2
    var hysteretic_tangent = history.yield_force * inverse_yield
    var damping = history.parameters.damping
    var elastic = history.elastic_shear
    var viscous_tangent = damping / elapsed if damping != 0.0 else 0.0
    for i in range(2):
        force[i + 1] = (
            damping * velocity[i + 1] + history.yield_force * z[i] + elastic * displacement[i + 1]
        )
    tangent = [
        [
            viscous_tangent + hysteretic_tangent * (1.0 - z[0] * first) + elastic,
            hysteretic_tangent * (ratio12 - z[0] * second),
        ],
        [
            hysteretic_tangent * (ratio21 - z[1] * first),
            viscous_tangent + hysteretic_tangent * (1.0 - z[1] * second) + elastic,
        ],
    ]
    return True


def _update_hdr_shear(
    mut history: RubberBearingHistory,
    displacement: _BearingVector,
    previous: _BearingVector,
    mut force: _BearingVector,
    mut tangent: _ShearMatrix,
):
    ref coefficients = history.parameters.hdr_coefficients
    var a1 = coefficients[0]
    var a2 = coefficients[1]
    var a3 = coefficients[2]
    var b1 = coefficients[3]
    var b2 = coefficients[4]
    var b3 = coefficients[5]
    var c1 = coefficients[6]
    var c2 = coefficients[7]
    var c3 = coefficients[8]
    var c4 = coefficients[9]
    ref current = history.hdr
    ref old = history.committed_hdr
    var u: _Shear = [displacement[1], displacement[2]]
    var du: _Shear = [u[0] - previous[1], u[1] - previous[2]]
    var length = _norm(u[0], u[1])
    var previous_length = _norm(previous[1], previous[2])
    var delta_u = _norm(du[0], du[1])
    var direction = _Shear(fill=0)
    if delta_u > _EPSILON:
        direction = [du[0] / delta_u, du[1] / delta_u]
    if length > old.max_shear:
        current.max_shear = length
        current.min_shear = old.min_shear + (current.max_shear - old.max_shear)
        current.scragging = old.scragging
    if length < old.min_shear:
        current.max_shear = old.max_shear
        current.min_shear = length
        current.scragging = old.scragging - (current.min_shear - old.min_shear)
    if length < previous_length:
        current.mullins = old.mullins + previous_length - length

    var k1 = exp(-c1 * pow(current.scragging, 3.0))
    var k2 = exp(-c2 * pow(current.scragging, 3.0))
    var k2_old = exp(-c2 * pow(old.scragging, 3.0))
    var softening = c3 + (1.0 - c3) * exp(-c4 * pow(current.mullins, 3.0))
    var radius = b1 + k2 * b2 * pow(length, 2.0)
    var old_radius = b1 + k2_old * b2 * pow(previous_length, 2.0)
    var range_previous = _norm(
        old_radius * direction[0] - old.force[0], old_radius * direction[1] - old.force[1]
    )
    var delta = range_previous / (1.0 + b3 * delta_u)
    var surface: _Shear = [
        radius * direction[0] - old.force[0],
        radius * direction[1] - old.force[1],
    ]
    var surface_norm = _norm(surface[0], surface[1])
    var normal = _Shear(fill=0)
    if surface_norm > _EPSILON:
        normal = [surface[0] / surface_norm, surface[1] / surface_norm]

    var elastic = a1 + a2 * pow(length, 2.0) + a3 * pow(length, 4.0)
    var dk1_ds = -3.0 * c1 * pow(current.scragging, 2.0) * k1
    var dk2_ds = -3.0 * c2 * pow(current.scragging, 2.0) * k2
    var dm_dm = (
        -3.0 * c4 * (1.0 - c4) * pow(current.mullins, 2.0) * exp(-c4 * pow(current.mullins, 3.0))
    )
    var radius_gradient = _Shear(fill=0)
    var delta_gradient = _Shear(fill=0)
    var direction_gradient = _ShearMatrix(fill=_Shear(fill=0))
    var scragging_gradient = _Shear(fill=0)
    var mullins_gradient = _Shear(fill=0)
    var surface_gradient = _ShearMatrix(fill=_Shear(fill=0))
    for i in range(2):
        current.force[i] = radius * direction[i] - delta * normal[i]
        force[i + 1] = k1 * softening * elastic * u[i] + current.force[i]
        if length < old.min_shear and length > _EPSILON:
            scragging_gradient[i] = -u[i] / length
        if length < previous_length and length > _EPSILON:
            mullins_gradient[i] = -u[i] / length
        radius_gradient[i] = b2 * (
            2.0 * k2 * u[i] + pow(length, 2.0) * dk2_ds * scragging_gradient[i]
        )
        delta_gradient[i] = -range_previous * b3 * direction[i] / pow(1.0 + b3 * delta_u, 2.0)
    for i in range(2):
        for j in range(2):
            var identity = 1.0 if i == j else 0.0
            if delta_u > _EPSILON:
                direction_gradient[i][j] = (identity - direction[i] * direction[j]) / delta_u
            surface_gradient[i][j] = (
                direction[i] * radius_gradient[j] + radius * direction_gradient[i][j]
            )
    for i in range(2):
        for j in range(2):
            var identity = 1.0 if i == j else 0.0
            var dnormal = 0.0
            if surface_norm > _EPSILON:
                for k in range(2):
                    var unit = 1.0 if i == k else 0.0
                    dnormal += (
                        (unit - normal[i] * normal[k]) / surface_norm * surface_gradient[k][j]
                    )
            var elastic_tangent = k1 * softening * (
                elastic * identity + 2.0 * (a2 + 2.0 * a3 * pow(length, 2.0)) * u[i] * u[j]
            ) + elastic * u[i] * (
                softening * dk1_ds * scragging_gradient[j] + k1 * dm_dm * mullins_gradient[j]
            )
            tangent[i][j] = (
                elastic_tangent
                + surface_gradient[i][j]
                - (normal[i] * delta_gradient[j] + delta * dnormal)
            )


def update_rubber_bearing(
    mut history: RubberBearingHistory,
    displacement: _BearingVector,
    committed_displacement: _BearingVector,
    velocity: _BearingVector,
    time: Float64,
    committed_z: _Shear,
    mut z: _Shear,
    mut force: _BearingVector,
    mut tangent: _ShearMatrix,
) -> Bool:
    ref p = history.parameters
    history.time = time
    if p.lead_core and time < history.committed_time:
        history.committed_time = 0.0
    var elapsed = time - history.committed_time
    if p.heating and elapsed != 0.0 and time > 0.0:
        history.temperature = _lead_temperature(
            history, _norm(velocity[1], velocity[2]), committed_z, elapsed
        )
    var axial = displacement[0]
    var onset = history.current_cavitation / history.axial_stiffness
    var cavitation = history.cavitation_force
    var shape = history.rubber_height * p.cavitation_parameter
    var initial_onset = history.cavitation_displacement
    history.axial_tangent = history.axial_stiffness
    force[0] = history.axial_tangent * axial
    if p.buckling and axial <= history.buckling_displacement:
        history.axial_tangent = history.initial_tangent[0] / 10000.0
        force[0] = history.least_buckling + history.axial_tangent * (
            axial - history.buckling_displacement
        )
    elif p.cavitation and (axial > onset or (p.hdr and axial == onset)):
        var max_axial = history.max_tension_displacement
        if axial < max_axial:
            var max_force = cavitation * (
                1.0
                + (1.0 / shape) * (1.0 - exp(-p.cavitation_parameter * (max_axial - initial_onset)))
            )
            history.axial_tangent = (max_force - history.current_cavitation) / (max_axial - onset)
            force[0] = history.current_cavitation + history.axial_tangent * (axial - onset)
        else:
            var exponential = exp(-p.cavitation_parameter * (axial - initial_onset))
            history.axial_tangent = (cavitation / history.rubber_height) * exponential
            force[0] = cavitation * (1.0 + (1.0 / shape) * (1.0 - exponential))

    if p.hdr:
        _update_hdr_shear(history, displacement, committed_displacement, force, tangent)
    elif not _update_rubber_shear(
        history,
        displacement,
        committed_displacement,
        velocity,
        elapsed,
        committed_z,
        z,
        force,
        tangent,
    ):
        return False
    for i in range(3, 6):
        force[i] = history.initial_tangent[i] * displacement[i]
    return True
