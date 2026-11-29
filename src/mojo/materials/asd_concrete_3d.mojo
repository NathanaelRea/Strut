from std.collections import Array
from std.math import acos, cos, exp, sin, sqrt

from materials.asd_concrete_hardening import ASDHardeningLaw
from materials.j2_plasticity import J2Vector, J2Tangent
from materials.plane_stress_condensation import (
    condense_plane_stress_tangent,
    plane_stress_inverse,
    update_plane_stress_strains,
)

comptime Vector3 = Array[Float64, 3]
comptime Matrix3 = Array[Float64, 9]
comptime PI = 3.14159265358979323846


def _principal(stress: J2Vector) -> Tuple[Vector3, Matrix3]:
    var values: Vector3 = [stress[0], stress[1], stress[2]]
    var off: Vector3 = [stress[3], stress[4], stress[5]]
    var diagonal = values.copy()
    var shift = Vector3(fill=0.0)
    var vectors: Matrix3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    var sweep = 0
    var norm = abs(off[0]) + abs(off[1]) + abs(off[2])
    while norm > 1.0e-8:
        var threshold = 0.011 * norm if sweep < 3 else 0.0
        for i in range(3):
            var j = (i + 1) % 3
            var k = (j + 1) % 3
            var entry = off[i]
            var test = 100.0 * abs(entry)
            if abs(values[i]) + test == abs(values[i]) and abs(values[j]) + test == abs(values[j]):
                off[i] = 0.0
                continue
            if abs(entry) <= threshold:
                continue
            off[i] = 0.0
            var span = values[j] - values[i]
            var t: Float64
            if abs(span) + test == abs(span):
                t = entry / span
            else:
                var ratio = span / entry
                var magnitude = 2.0 / (abs(ratio) + sqrt(4.0 + ratio * ratio))
                t = magnitude if ratio > 0.0 else -magnitude
            var c = 1.0 / sqrt(1.0 + t * t)
            var s = t * c
            var tau = s / (1.0 + c)
            var change = t * entry
            shift[i] -= change
            shift[j] += change
            values[i] -= change
            values[j] += change
            var h = off[j]
            var g = off[k]
            off[j] = h + s * (g - h * tau)
            off[k] = g - s * (h + g * tau)
            for row in range(3):
                g = vectors[3 * row + i]
                h = vectors[3 * row + j]
                vectors[3 * row + i] = g - s * (h + g * tau)
                vectors[3 * row + j] = h + s * (g - h * tau)
        for i in range(3):
            diagonal[i] += shift[i]
            values[i] = diagonal[i]
            shift[i] = 0.0
        sweep += 1
        norm = abs(off[0]) + abs(off[1]) + abs(off[2])

    for i in [0, 1, 0]:
        var j = i + 1
        if values[i] < values[j]:
            var value = values[i]
            values[i] = values[j]
            values[j] = value
            for row in range(3):
                var index = 3 * row + i
                value = vectors[index]
                vectors[index] = vectors[index + 1]
                vectors[index + 1] = value
    return (values^, vectors^)


def _projectors(values: Vector3, vectors: Matrix3) -> Tuple[J2Tangent, J2Tangent]:
    var tension = J2Tangent(fill=0.0)
    var compression = J2Tangent(fill=0.0)
    for k in range(3):
        var x = vectors[k]
        var y = vectors[3 + k]
        var z = vectors[6 + k]
        var normal: J2Vector = [x * x, y * y, z * z, x * y, y * z, z * x]
        var t = 1.0 if values[k] > 0.0 else (0.0 if values[k] < 0.0 else 0.5)
        var c = 1.0 - t
        for i in range(6):
            for j in range(6):
                var entry = (1.0 if j < 3 else 2.0) * normal[i] * normal[j]
                if t > 0.0:
                    tension[6 * i + j] += t * entry
                if c > 0.0:
                    compression[6 * i + j] += c * entry
    for i in range(6):
        for j in range(6):
            var p = 6 * i + j
            var remainder = -tension[p] - compression[p]
            if i == j:
                remainder += 1.0
            tension[p] += 0.5 * remainder
            compression[p] += 0.5 * remainder
    return (tension^, compression^)


def asd_crack_normals(divisions: Int) -> List[Vector3]:
    var normals: List[Vector3] = []
    if divisions <= 0:
        return normals^
    var delta = PI / 2.0 / Float64(divisions)
    var count = 2 * divisions
    for j in range(count):
        var ay = Float64(j) * delta
        for i in range(1 if j == 0 else count):
            var ax = Float64(i) * delta
            normals.append([cos(ax) * sin(ay), sin(ax) * sin(ay), cos(ay)])
    return normals^


def _dot(left: Vector3, right: Vector3) -> Float64:
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]


def _nearest_normal(normals: List[Vector3], direction: Vector3) -> Int:
    var index = 0
    var closest = -1.0
    for i in range(len(normals)):
        var cosine = abs(_dot(normals[i], direction))
        if cosine > closest:
            index = i
            closest = cosine
    return index


def _update_planes(
    normals: List[Vector3],
    direction: Vector3,
    index: Int,
    angle: Float64,
    x: Float64,
    mut history: List[Float64],
):
    var sigma = max(1.0e-6, angle) / 2.3546
    var denominator = 2.0 * sigma * sigma
    for i in range(len(normals)):
        var theta = acos(abs(_dot(direction, normals[i])))
        var zero = exp(-(theta**2) / denominator)
        var positive = exp(-((theta + PI) ** 2) / denominator)
        var negative = exp(-((theta - PI) ** 2) / denominator)
        var weighted = x * max(zero, max(positive, negative))
        if weighted > history[i]:
            history[i] = weighted
    history[index] = max(history[index], x)


@fieldwise_init
struct ASDConcrete3D(ImplicitlyCopyable, Movable):
    var E: Float64
    var nu: Float64
    var Kc: Float64
    var eta: Float64
    var cdf: Float64
    var tensile: ASDHardeningLaw
    var compressive: ASDHardeningLaw
    var strength_ratio: Float64
    var normals_t: List[Vector3]
    var normals_c: List[Vector3]
    var smoothing_angle: Float64
    var reference_length: Float64
    var regularize: Bool
    var tangent: Bool
    var implex: Bool
    var implex_alpha: Float64
    var implex_control: Bool
    var implex_tolerance: Float64
    var implex_min_step: Float64
    var characteristic_length: Float64

    def __init__(out self, *, copy: Self):
        self.E = copy.E
        self.nu = copy.nu
        self.Kc = copy.Kc
        self.eta = copy.eta
        self.cdf = copy.cdf
        self.tensile = copy.tensile
        self.compressive = copy.compressive
        self.strength_ratio = copy.strength_ratio
        self.normals_t = copy.normals_t.copy()
        self.normals_c = copy.normals_c.copy()
        self.smoothing_angle = copy.smoothing_angle
        self.reference_length = copy.reference_length
        self.regularize = copy.regularize
        self.tangent = copy.tangent
        self.implex = copy.implex
        self.implex_alpha = copy.implex_alpha
        self.implex_control = copy.implex_control
        self.implex_tolerance = copy.implex_tolerance
        self.implex_min_step = copy.implex_min_step
        self.characteristic_length = copy.characteristic_length

    def initial_tangent(self) -> J2Tangent:
        var mu2 = self.E / (1.0 + self.nu)
        var lame = self.nu * mu2 / (1.0 - 2.0 * self.nu)
        var shear = 0.5 * mu2
        var stiffness = J2Tangent(fill=0.0)
        for i in range(3):
            for j in range(3):
                stiffness[6 * i + j] = mu2 + lame if i == j else lame
            stiffness[7 * (i + 3)] = shear
        return stiffness^

    def regularize_for_length(mut self, length: Float64):
        self.characteristic_length = length
        if self.regularize:
            self.tensile.regularize(length, self.reference_length)
            self.compressive.regularize(length, self.reference_length)

    def criterion(self, s1: Float64, s2: Float64, s3: Float64, scale: Float64) -> Float64:
        var fb = 1.16
        var gamma = 3.0 * (1.0 - self.Kc) / (2.0 * self.Kc - 1.0)
        var alpha = (fb - 1.0) / (2.0 * fb - 1.0)
        var trace = s1 + s2 + s3
        var mean = trace / 3.0
        var a = s1 - mean
        var b = s2 - mean
        var c = s3 - mean
        var j2 = 0.5 * (a * a + b * b + c * c)
        var beta = self.strength_ratio * (1.0 - alpha) - (1.0 + alpha)
        return (
            (
                1.0
                / (1.0 - alpha)
                * (alpha * trace + sqrt(3.0 * j2) + beta * max(0.0, s1) - gamma * max(0.0, -s1))
            )
            * scale
            / self.E
        )


@fieldwise_init
struct ASDConcreteHistory(ImplicitlyCopyable, Movable):
    var strain: J2Vector
    var effective: J2Vector
    var tensile: List[Float64]
    var compressive: List[Float64]
    var tensile_previous: List[Float64]
    var compressive_previous: List[Float64]
    var tensile_index: Int
    var compressive_index: Int
    var positive_projector: J2Tangent
    var mix_ratio: Float64
    var dt: Float64
    var first_dt: Float64
    var committed: Bool
    var tensile_max: Float64
    var compressive_max: Float64
    var crack_normal: Vector3
    var crush_normal: Vector3

    def __init__(out self, mat: ASDConcrete3D):
        self.strain = J2Vector(fill=0.0)
        self.effective = J2Vector(fill=0.0)
        self.tensile = []
        self.tensile.resize(max(1, len(mat.normals_t)), 0.0)
        self.compressive = []
        self.compressive.resize(max(1, len(mat.normals_c)), 0.0)
        self.tensile_previous = self.tensile.copy()
        self.compressive_previous = self.compressive.copy()
        self.tensile_index = 0
        self.compressive_index = 0
        self.positive_projector = J2Tangent(fill=0.0)
        for i in range(6):
            self.positive_projector[7 * i] = 0.5
        self.mix_ratio = 0.0
        self.dt = 0.0
        self.first_dt = 0.0
        self.committed = False
        self.crush_normal = Vector3(fill=0.0)
        self.crack_normal = Vector3(fill=0.0)
        self.compressive_max = 0.0
        self.tensile_max = 0.0

    def __init__(out self, *, copy: Self):
        self.strain = copy.strain.copy()
        self.effective = copy.effective.copy()
        self.tensile = copy.tensile.copy()
        self.compressive = copy.compressive.copy()
        self.tensile_previous = copy.tensile_previous.copy()
        self.compressive_previous = copy.compressive_previous.copy()
        self.tensile_index = copy.tensile_index
        self.compressive_index = copy.compressive_index
        self.positive_projector = copy.positive_projector.copy()
        self.mix_ratio = copy.mix_ratio
        self.dt = copy.dt
        self.first_dt = copy.first_dt
        self.committed = copy.committed
        self.crush_normal = copy.crush_normal.copy()
        self.crack_normal = copy.crack_normal.copy()
        self.compressive_max = copy.compressive_max
        self.tensile_max = copy.tensile_max


@fieldwise_init
struct ASDConcreteTrial(ImplicitlyCopyable, Movable):
    var history: ASDConcreteHistory
    var stress: J2Vector
    var tangent: J2Tangent
    var tensile_damage: Float64
    var compressive_damage: Float64
    var error: Float64

    def __init__(out self, *, copy: Self):
        self.history = copy.history
        self.stress = copy.stress.copy()
        self.tangent = copy.tangent.copy()
        self.tensile_damage = copy.tensile_damage
        self.compressive_damage = copy.compressive_damage
        self.error = copy.error


def _plastic_damage(x: Float64, effective: Float64, plastic: Float64, E: Float64) -> Float64:
    var scaled = (x - plastic) * E
    return 1.0 - effective / scaled if scaled > 0.0 else 0.0


def _mix(tension: Float64, compression: Float64, ratio: Float64) -> Float64:
    return 1.0 - (1.0 - compression) * (1.0 - ratio * tension)


def _compute(
    mat: ASDConcrete3D,
    committed: ASDConcreteHistory,
    strain: J2Vector,
    dt: Float64,
    explicit: Bool,
    tangent: Bool,
) -> ASDConcreteTrial:
    var history = committed
    history.strain = strain.copy()
    history.dt = dt
    history.first_dt = committed.first_dt if committed.committed else dt
    history.committed = True
    history.tensile_previous = committed.tensile.copy()
    history.compressive_previous = committed.compressive.copy()
    var elastic = mat.initial_tangent()
    var stress_eff = committed.effective.copy()
    for i in range(6):
        var increment = 0.0
        for j in range(6):
            increment += elastic[6 * i + j] * (strain[j] - committed.strain[j])
        stress_eff[i] += increment
    var principal = Vector3(fill=0.0)
    var vectors = Matrix3(fill=0.0)
    var pt: J2Tangent
    var pc: J2Tangent
    if explicit:
        pt = committed.positive_projector.copy()
        pc = J2Tangent(fill=0.0)
        for i in range(6):
            for j in range(6):
                pc[6 * i + j] = (1.0 if i == j else 0.0) - pt[6 * i + j]
    else:
        var decomposed = _principal(stress_eff)
        principal = decomposed[0].copy()
        vectors = decomposed[1].copy()
        var split = _projectors(principal, vectors)
        pt = split[0].copy()
        pc = split[1].copy()
        var t_normal: Vector3 = [vectors[0], vectors[3], vectors[6]]
        var c_normal: Vector3 = [vectors[2], vectors[5], vectors[8]]
        history.tensile_index = _nearest_normal(mat.normals_t, t_normal)
        history.compressive_index = _nearest_normal(mat.normals_c, c_normal)
        var numerator = 0.0
        var denominator = 0.0
        for i in range(3):
            var stress = principal[i] * mat.cdf if principal[i] > 0.0 else principal[i]
            if stress > 0.0:
                numerator += stress
            denominator += abs(stress)
        history.mix_ratio = numerator / denominator if denominator > 0.0 else 0.0
        history.positive_projector = pt.copy()

    var t_index = history.tensile_index
    var c_index = history.compressive_index
    var ht = mat.tensile.evaluate(history.tensile[t_index])
    var hc = mat.compressive.evaluate(history.compressive[c_index])
    var tensile_plastic = ht.plastic_strain(mat.E)
    var compressive_plastic = hc.plastic_strain(mat.E)
    if explicit:
        var previous_dt = committed.dt if committed.committed else dt
        var factor = dt / previous_dt * mat.implex_alpha if previous_dt > 0.0 else 1.0
        for i in range(len(history.tensile)):
            var x = committed.tensile[i]
            history.tensile[i] = x + factor * (x - committed.tensile_previous[i])
        for i in range(len(history.compressive)):
            var x = committed.compressive[i]
            history.compressive[i] = x + factor * (x - committed.compressive_previous[i])
        ht = mat.tensile.evaluate(history.tensile[t_index])
        hc = mat.compressive.evaluate(history.compressive[c_index])
    else:
        var rate_old = 0.0
        var rate_new = 1.0
        if dt > 0.0 and mat.eta > 0.0:
            rate_old = mat.eta / (mat.eta + dt)
            rate_new = dt / (mat.eta + dt)
        var tensile_strain = 0.0
        if principal[0] >= mat.tensile.stress_tolerance:
            tensile_strain = mat.criterion(
                principal[0], principal[1], principal[2], 1.0 / mat.strength_ratio
            )
        var compressive_strain = mat.criterion(
            min(principal[0], 0.0), min(principal[1], 0.0), min(principal[2], 0.0), 1.0
        )
        var xt = tensile_strain + tensile_plastic
        var xc = compressive_strain + compressive_plastic
        if xt > ht.x:
            ht = mat.tensile.evaluate(rate_old * ht.x + rate_new * xt)
            var direction: Vector3 = [vectors[0], vectors[3], vectors[6]]
            _update_planes(
                mat.normals_t, direction, t_index, mat.smoothing_angle, ht.x, history.tensile
            )
            if xt > history.tensile_max:
                history.tensile_max = xt
                history.crack_normal = direction^
        if xc > hc.x:
            hc = mat.compressive.evaluate(rate_old * hc.x + rate_new * xc)
            var direction: Vector3 = [vectors[2], vectors[5], vectors[8]]
            _update_planes(
                mat.normals_c, direction, c_index, mat.smoothing_angle, hc.x, history.compressive
            )
            if xc > history.compressive_max:
                history.compressive_max = xc
                history.crush_normal = direction^

    var t_plastic = _plastic_damage(ht.x, ht.effective, tensile_plastic, mat.E)
    var c_plastic = _plastic_damage(hc.x, hc.effective, compressive_plastic, mat.E)
    var aux = mat.compressive.evaluate(ht.x * mat.strength_ratio)
    var aux_plastic = _plastic_damage(aux.x, aux.effective, aux.plastic_strain(mat.E), mat.E)
    c_plastic = _mix(aux_plastic, c_plastic, history.mix_ratio)
    hc.damage = _mix(aux.damage, hc.damage, history.mix_ratio)
    var td = ht.damage + t_plastic - ht.damage * t_plastic
    var cd = hc.damage + c_plastic - hc.damage * c_plastic

    var stress = J2Vector(fill=0.0)
    var stiffness = J2Tangent(fill=0.0)
    for i in range(6):
        var positive = 0.0
        var negative = 0.0
        for j in range(6):
            positive += pt[6 * i + j] * stress_eff[j]
            negative += pc[6 * i + j] * stress_eff[j]
        history.effective[i] = (1.0 - t_plastic) * positive + (1.0 - c_plastic) * negative
        stress[i] = (1.0 - td) * positive + (1.0 - cd) * negative
        if tangent:
            for j in range(6):
                for k in range(6):
                    var w = ((1.0 if i == k else 0.0) - td * pt[6 * i + k]) - cd * pc[6 * i + k]
                    stiffness[6 * i + j] += w * elastic[6 * k + j]
    return ASDConcreteTrial(history^, stress^, stiffness^, td, cd, 0.0)


def asd_concrete_trial(
    mat: ASDConcrete3D,
    committed: ASDConcreteHistory,
    strain: J2Vector,
    dt: Float64,
) -> ASDConcreteTrial:
    if mat.tangent and not mat.implex:
        var tangent = J2Tangent(fill=0.0)
        var perturbation = (mat.tensile.strain_tolerance + mat.compressive.strain_tolerance) / 2.0
        for j in range(6):
            var perturbed = strain.copy()
            perturbed[j] += perturbation
            var sample = _compute(mat, committed, perturbed, dt, False, False)
            for i in range(6):
                tangent[6 * i + j] = sample.stress[i]
        var result = _compute(mat, committed, strain, dt, False, False)
        for i in range(6):
            for j in range(6):
                tangent[6 * i + j] = (tangent[6 * i + j] - result.stress[i]) / perturbation
        result.tangent = tangent^
        return result^
    var result = _compute(mat, committed, strain, dt, mat.implex, True)
    if mat.implex_control and mat.implex:
        var implicit = _compute(mat, committed, strain, dt, False, False)
        result.error = max(
            abs(result.tensile_damage - implicit.tensile_damage),
            abs(result.compressive_damage - implicit.compressive_damage),
        )
    return result^


def asd_concrete_commit(
    mat: ASDConcrete3D,
    committed: ASDConcreteHistory,
    mut trial: ASDConcreteTrial,
):
    if mat.implex:
        var implicit = _compute(
            mat, committed, trial.history.strain, trial.history.dt, False, False
        )
        trial.error = max(
            abs(trial.tensile_damage - implicit.tensile_damage),
            abs(trial.compressive_damage - implicit.compressive_damage),
        )
        trial.history = implicit.history
        trial.stress = implicit.stress.copy()
        trial.tensile_damage = implicit.tensile_damage
        trial.compressive_damage = implicit.compressive_damage


def asd_concrete_wrapped_trial(
    mat: ASDConcrete3D,
    committed: ASDConcreteHistory,
    mut strain: J2Vector,
    membrane_only: Bool,
    dt: Float64,
) -> ASDConcreteTrial:
    var trial = asd_concrete_trial(mat, committed, strain, dt)
    var inverse = plane_stress_inverse(trial.tangent, membrane_only)
    for iteration in range(21):
        if iteration > 0:
            trial = asd_concrete_trial(mat, committed, strain, dt)
            inverse = plane_stress_inverse(trial.tangent, membrane_only)
        if asd_trial_failed(mat, trial):
            break
        if update_plane_stress_strains(trial.stress, inverse, strain, membrane_only) <= 1.0e-8:
            break
    condense_plane_stress_tangent(trial.tangent, inverse, membrane_only)
    return trial^


def asd_characteristic_length(points: List[SIMD[DType.float64, 4]]) -> Float64:
    var length = 1.0e15
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            var delta = points[j] - points[i]
            length = min(
                length, sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
            )
    return length


def asd_trial_failed(mat: ASDConcrete3D, trial: ASDConcreteTrial) -> Bool:
    return (
        mat.implex
        and mat.implex_control
        and trial.error > mat.implex_tolerance
        and trial.history.dt >= mat.implex_min_step * trial.history.first_dt
    )
