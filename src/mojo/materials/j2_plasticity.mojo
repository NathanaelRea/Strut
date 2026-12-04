from std.collections import Array
from std.math import exp, sqrt

comptime J2Vector = Array[Float64, 6]
comptime J2Tangent = Array[Float64, 36]
comptime ROOT_TWO_THIRDS = 0.816496580927726


@fieldwise_init
struct J2Definition(ImplicitlyCopyable, Movable):
    var bulk: Float64
    var shear: Float64
    var sig0: Float64
    var sig_inf: Float64
    var delta: Float64
    var hardening: Float64
    var eta: Float64
    var kinematic: Optional[Float64]

    def strength(self, xi: Float64) -> Float64:
        return (
            self.sig_inf + (self.sig0 - self.sig_inf) * exp(-self.delta * xi) + self.hardening * xi
        )

    def slope(self, xi: Float64) -> Float64:
        return (self.sig0 - self.sig_inf) * (-self.delta) * exp(-self.delta * xi) + self.hardening


def _deviator(i: Int, j: Int) -> Float64:
    if i < 3 and j < 3:
        return 2.0 / 3.0 if i == j else -1.0 / 3.0
    return 0.5 if i == j else 0.0


@fieldwise_init
struct J2History(ImplicitlyCopyable, Movable):
    var plastic: J2Vector
    var xi: Float64
    var backstress: J2Vector

    def __init__(out self):
        self.plastic = J2Vector(fill=0.0)
        self.xi = 0.0
        self.backstress = J2Vector(fill=0.0)

    def __init__(out self, *, copy: Self):
        self.plastic = copy.plastic.copy()
        self.xi = copy.xi
        self.backstress = copy.backstress.copy()


@fieldwise_init
struct J2Trial(ImplicitlyCopyable, Movable):
    var history: J2History
    var strain: J2Vector
    var stress: J2Vector
    var tangent: J2Tangent

    def __init__(out self, *, copy: Self):
        self.history = copy.history
        self.strain = copy.strain.copy()
        self.stress = copy.stress.copy()
        self.tangent = copy.tangent.copy()


def _simplified_j2_trial(mat: J2Definition, committed: J2History, strain: J2Vector) -> J2Trial:
    var trace = strain[0] + strain[1] + strain[2]
    var two_shear = 2.0 * mat.shear
    var h_kin = mat.kinematic.value()
    var stress = J2Vector(fill=0.0)
    var relative = J2Vector(fill=0.0)
    for i in range(6):
        var deviator = strain[i] - trace / 3.0 if i < 3 else 0.5 * strain[i]
        stress[i] = two_shear * deviator - two_shear * committed.plastic[i]
        relative[i] = stress[i] - committed.backstress[i]
    var magnitude = 0.0
    for i in range(3):
        magnitude += relative[i] * relative[i] + 2.0 * relative[i + 3] * relative[i + 3]
    magnitude = sqrt(magnitude)
    var history = committed
    var direction = J2Vector(fill=0.0)
    var yield_stress = mat.sig0 + mat.hardening * committed.xi
    var yield_function = magnitude - ROOT_TWO_THIRDS * yield_stress
    var plastic_scale = 0.0
    var directional_tangent = 0.0
    if yield_function > 0.0:
        var denominator = two_shear + (2.0 / 3.0) * (mat.hardening + h_kin)
        var increment = yield_function / denominator
        for i in range(6):
            direction[i] = relative[i] / magnitude
            stress[i] -= two_shear * increment * direction[i]
            history.plastic[i] += increment * direction[i]
            history.backstress[i] += (2.0 / 3.0) * h_kin * increment * direction[i]
        history.xi += ROOT_TWO_THIRDS * increment
        plastic_scale = two_shear * increment / magnitude
        directional_tangent = two_shear * (plastic_scale - two_shear / denominator)
    for i in range(3):
        stress[i] += mat.bulk * trace
    var tangent = J2Tangent(fill=0.0)
    for i in range(6):
        for j in range(6):
            tangent[6 * i + j] = (mat.bulk if i < 3 and j < 3 else 0.0) + (
                two_shear * (1.0 - plastic_scale) * _deviator(i, j)
                + directional_tangent * direction[i] * direction[j]
            )
    return J2Trial(history^, strain.copy(), stress^, tangent^)


def simplified_j2_plane_stress_trial(
    mat: J2Definition, committed: J2History, strain: J2Vector
) -> J2Trial:
    var full_strain = strain.copy()
    var trial = _simplified_j2_trial(mat, committed, full_strain)
    for _ in range(25):
        if abs(trial.stress[2]) <= 1e-12:
            break
        var previous_strain = full_strain[2]
        full_strain[2] -= trial.stress[2] / trial.tangent[14]
        trial = _simplified_j2_trial(mat, committed, full_strain)
        if abs(full_strain[2] - previous_strain) <= 1e-12:
            break
    for row in [0, 1, 3]:
        for col in [0, 1, 3]:
            trial.tangent[6 * row + col] -= (
                trial.tangent[6 * row + 2] * trial.tangent[12 + col] / trial.tangent[14]
            )
    return trial^


def j2_trial[
    thermal: Bool = False
](mat: J2Definition, committed: J2History, strain: J2Vector, dt: Float64 = 0.0) -> J2Trial:
    if mat.kinematic:
        return _simplified_j2_trial(mat, committed, strain)
    var trace = strain[0] + strain[1] + strain[2]
    var two_shear = 2.0 * mat.shear
    var tolerance = 1.0e-8 * mat.sig0
    var deviator = J2Vector(fill=0.0)
    var stress = J2Vector(fill=0.0)
    var normal = J2Vector(fill=0.0)
    for i in range(6):
        deviator[i] = strain[i] - trace / 3.0 if i < 3 else 0.5 * strain[i]
        stress[i] = two_shear * (deviator[i] - committed.plastic[i])
    var norm_squared = 0.0
    for i in [0, 3, 5, 3, 1, 4, 5, 4, 2]:
        norm_squared += stress[i] * stress[i]
    var norm = sqrt(norm_squared)
    var inverse_norm = 0.0
    if norm > tolerance:
        inverse_norm = 1.0 / norm
        for i in range(6):
            normal[i] = inverse_norm * stress[i]
    var history = committed
    var gamma = 0.0
    var inverse_theta = 0.0
    if norm - ROOT_TWO_THIRDS * mat.strength(committed.xi) > 0.0:
        var viscosity = mat.eta / dt if thermal or (mat.eta > 0.0 and dt > 0.0) else 0.0
        var residual = 1.0
        for _ in range(26):
            if abs(residual) <= tolerance:
                break
            var xi = committed.xi + ROOT_TWO_THIRDS * gamma
            residual = norm - two_shear * gamma - ROOT_TWO_THIRDS * mat.strength(xi)
            residual -= viscosity * gamma
            var slope = -two_shear - (2.0 / 3.0) * mat.slope(xi) - viscosity
            gamma -= residual / slope
        gamma *= 1.0 - 1.0e-8
        history.xi += ROOT_TWO_THIRDS * gamma
        for i in range(6):
            history.plastic[i] += gamma * normal[i]
            stress[i] = two_shear * (deviator[i] - history.plastic[i])
        inverse_theta = 1.0 / (two_shear + (2.0 / 3.0) * mat.slope(history.xi) + viscosity)
    for i in range(3):
        stress[i] += mat.bulk * trace
    var tangent = J2Tangent(fill=0.0)
    var c2 = -two_shear * two_shear * inverse_theta
    var c3 = -two_shear * two_shear * gamma * inverse_norm
    for i in range(6):
        for j in range(6):
            var product = normal[i] * normal[j]
            var deviator_entry = _deviator(i, j)
            tangent[6 * i + j] = (mat.bulk if i < 3 and j < 3 else 0.0) + two_shear * deviator_entry
            tangent[6 * i + j] += c2 * product + c3 * (deviator_entry - product)
    return J2Trial(history^, strain.copy(), stress^, tangent^)


def j2_plane_stress_trial(
    mat: J2Definition,
    committed: J2History,
    strain: J2Vector,
    plate: Bool = False,
    wrapped: Bool = False,
    dt: Float64 = 0.0,
) -> J2Trial:
    var full_strain = strain.copy()
    var tolerance = 1.0e-8 if plate else 1.0e-8 * mat.sig0
    var trial = j2_trial(mat, committed, full_strain, dt)
    for iteration in range(21 if wrapped else 26):
        if iteration > 0:
            trial = j2_trial(mat, committed, full_strain, dt)
        full_strain[2] -= trial.stress[2] / trial.tangent[14]
        if abs(trial.stress[2]) <= tolerance:
            break
    trial.strain[2] = full_strain[2]
    condense_j2_tangent(trial.tangent, plate)
    return trial^


def condense_j2_tangent(mut tangent: J2Tangent, plate: Bool):
    var active = [0, 1, 3, 4, 5]
    var count = 5 if plate else 3
    for i in range(count):
        var row = active[i]
        for j in range(count):
            var col = active[j]
            tangent[6 * row + col] -= tangent[6 * row + 2] * tangent[12 + col] / tangent[14]


struct J2PlateState(ImplicitlyCopyable, Movable):
    var committed: J2History
    var trial: J2History
    var thickness_strain: Float64
    var trial_stress: J2Vector

    def __init__(out self):
        self.committed = J2History()
        self.trial = J2History()
        self.thickness_strain = 0.0
        self.trial_stress = J2Vector(fill=0.0)

    def __init__(out self, *, copy: Self):
        self.committed = copy.committed
        self.trial = copy.trial
        self.thickness_strain = copy.thickness_strain
        self.trial_stress = copy.trial_stress.copy()

    def commit(mut self):
        self.committed = self.trial
