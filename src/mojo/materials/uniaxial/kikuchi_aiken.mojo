from std.ffi import external_call
from std.math import pi

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from tag_types import UniMaterialTypeTag


@fieldwise_init
struct KikuchiAikenStep(ImplicitlyCopyable):
    var elastic: Bool
    var maximum_strain: Float64
    var direction: Int
    var index: Int
    var q2: Float64


@fieldwise_init
struct KikuchiAikenReversal(ImplicitlyCopyable):
    var begin: Float64
    var end: Float64
    var q2: Float64
    var b: Float64
    var alpha: Float64


struct KikuchiAikenHistory(Copyable, Movable):
    var committed: KikuchiAikenStep
    var trial: KikuchiAikenStep
    var reversals: List[KikuchiAikenReversal]
    var xm: Float64
    var fm: Float64
    var stiffness: Float64
    var n: Float64
    var p: Float64
    var u: Float64
    var a: Float64
    var c: Float64

    def __init__(out self):
        self.committed = KikuchiAikenStep(True, 0.0, 0, 0, 0.0)
        self.trial = self.committed
        self.reversals = [KikuchiAikenReversal(0.0, 0.0, 0.0, 0.0, 0.0)]
        self.xm = 0.0
        self.fm = 0.0
        self.stiffness = 0.0
        self.n = 0.0
        self.p = 0.0
        self.u = 0.0
        self.a = 0.0
        self.c = 0.0

    def __init__(out self, *, copy: Self):
        self.committed = copy.committed
        self.trial = copy.trial
        self.reversals = copy.reversals.copy()
        self.xm = copy.xm
        self.fm = copy.fm
        self.stiffness = copy.stiffness
        self.n = copy.n
        self.p = copy.p
        self.u = copy.u
        self.a = copy.a
        self.c = copy.c


def _pow(base: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](base, exponent)


def _exp(x: Float64) -> Float64:
    return external_call["exp", Float64](x)


def _bisect(heq: Float64, u: Float64, upper: Float64, limit: Float64, hdr: Bool) -> Float64:
    var rhs = (2.0 * u - pi * heq) / (2.0 * u)
    var lower = 0.0
    var high = upper
    while high > lower:
        var midpoint = (lower + high) / 2.0
        var lhs = (1.0 - _exp(-2.0 * midpoint)) / midpoint
        if abs((lhs - rhs) / rhs) < 1.0e-6 or midpoint == lower or midpoint == high:
            return min(midpoint, limit)
        if lhs < rhs:
            high = midpoint
        else:
            lower = midpoint
            if hdr and lower > limit:
                return limit
    return limit


def _lrb_parameters(
    definition: UniMaterialDefinition, strain: Float64, deform: Float64
) -> Tuple[Float64, Float64, Float64]:
    ref corrections = definition.parameters.value()[]
    var height = definition.p2
    var qd100 = (
        definition.p5 * definition.p4 * _exp(-0.00879 * (corrections[0] - 15.0)) * corrections[2]
    )
    var kd100 = (
        (definition.p3 * definition.p1 / height + definition.p6 * definition.p4 / height)
        * _exp(-0.00271 * (corrections[0] - 15.0))
        * corrections[1]
    )
    var qd_factor = 1.0
    if strain < 0.1:
        qd_factor = 2.036 * _pow(strain, 0.410)
    elif strain < 0.5:
        qd_factor = 1.106 * _pow(strain, 0.145)
    var kd_factor = 0.0482025 * _pow(strain - 2.0, 2.0) + 0.92019
    if strain < 0.25:
        kd_factor = 0.779 * _pow(strain, -0.43)
    elif strain < 1.0:
        kd_factor = _pow(strain, -0.25)
    elif strain < 2.0:
        kd_factor = _pow(strain, -0.12)
    var qd = qd_factor * qd100
    var kd = kd_factor * kd100
    var ku = kd_factor * (definition.p7 * kd100)
    var stiffness = (qd + kd * deform) / deform
    var yield_displacement = qd / (ku - kd)
    var yield_force = ku * yield_displacement
    var max_force = qd + kd * deform
    var damping_factor = 1.0 if strain < 2.0 else 1.0 + 0.036375 * _pow(strain - 2.0, 2.0)
    var damping = damping_factor * (2.0 * qd / pi / max_force * (1.0 - yield_force / ku / deform))
    return (stiffness, damping, qd / (stiffness * deform))


def kikuchi_aiken_initial(definition: UniMaterialDefinition) -> Float64:
    if definition.mat_type == UniMaterialTypeTag.KikuchiAikenHDR:
        return (
            _hdr_modulus(Int(definition.p0), 0.05) * definition.p3 * definition.p1 / definition.p2
        )
    return _lrb_parameters(definition, 0.05, abs(0.05 * definition.p2))[0]


def _loop_value(a: Float64, b: Float64, c: Float64, dx: Float64, base: Float64) -> Float64:
    return base - 2.0 * _exp(-a * dx) + b * dx * _exp(-c * dx)


def _loop_tangent(a: Float64, b: Float64, c: Float64, dx: Float64) -> Float64:
    return 2.0 * a * _exp(-a * dx) + b * _exp(-c * dx) - b * c * dx * _exp(-c * dx)


def _reversal_b(
    definition: UniMaterialDefinition,
    h: KikuchiAikenHistory,
    hdr: Bool,
    strain: Float64,
    deform: Float64,
    threshold: Float64,
) -> Float64:
    if strain < threshold:
        return 0.0
    var damping: Float64
    var u: Float64
    if hdr:
        damping = _hdr_damping(Int(definition.p0), strain) * definition.p4
        u = _hdr_u(Int(definition.p0), strain) * definition.p5
    else:
        var properties = _lrb_parameters(definition, strain, deform)
        damping = properties[1]
        u = properties[2]
    return h.c * h.c * (pi * damping / u - (2.0 + 2.0 / h.a * (_exp(-2.0 * h.a) - 1.0)))


def kikuchi_aiken_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, eps: Float64
):
    ref h = state.kikuchi_aiken[0]
    var hdr = definition.mat_type == UniMaterialTypeTag.KikuchiAikenHDR
    var area = definition.p1
    var height = definition.p2
    var kind = Int(definition.p0)
    var rs = definition.p6 if hdr else definition.parameters.value()[][3]
    var rf = definition.p7 if hdr else definition.parameters.value()[][4]
    var deform = eps * (rs / rf)
    var strain = deform / height
    var old_strain = state.eps_c / height
    var increment = strain - old_strain if hdr else deform - state.eps_c
    state.eps_t = deform
    if abs(increment) < 2.220446049250313e-16:
        state.sig_t = state.sig_c
        state.tangent_t = state.tangent_c
        return
    h.trial.direction = 1 if increment > 0.0 else -1
    h.trial.index = h.committed.index
    var magnitude = abs(strain)
    if magnitude > 0.05:
        h.trial.elastic = False
    if magnitude > h.committed.maximum_strain:
        h.trial.maximum_strain = magnitude

    var threshold = 2.0
    var limit = 26.501472
    if hdr:
        var thresholds = [1.4, 1.3, 1.5, 1.2, 1.5, 1.5]
        var limits = [10.19171, 10.38035, 12.5603, 15.7279, 10.5057, 10.3411]
        threshold = thresholds[kind - 1]
        limit = limits[kind - 1]

    if h.trial.elastic or magnitude == h.trial.maximum_strain:
        var evaluation_strain = max(magnitude, 0.05)
        var damping: Float64
        if hdr:
            h.stiffness = _hdr_modulus(kind, evaluation_strain) * definition.p3
            damping = _hdr_damping(kind, evaluation_strain) * definition.p4
            h.u = _hdr_u(kind, evaluation_strain) * definition.p5
            h.n = _hdr_n(kind, magnitude)
            var constants = [5.0, 6.0, 5.5, 6.0, 6.0, 6.0]
            h.c = constants[kind - 1]
            h.xm = magnitude
        else:
            var properties = _lrb_parameters(
                definition, evaluation_strain, evaluation_strain * height
            )
            h.stiffness = properties[0]
            damping = properties[1]
            h.u = properties[2]
            h.n = 8.0
            h.p = 0.0 if magnitude < 2.0 else -0.30226 + 0.15113 * magnitude
            h.c = 6.0
            h.xm = abs(deform)
        h.a = (
            _bisect(damping, h.u, 20.0 if hdr else 50.0, limit, hdr) if magnitude
            < threshold else limit
        )
        h.fm = h.stiffness * h.xm

    var x = 0.0
    if h.xm > 0.0:
        x = (strain if hdr else deform) / h.xm
    var direction = Float64(h.trial.direction)
    if not h.trial.elastic:
        if increment * Float64(h.committed.direction) < 0.0:
            var index = h.trial.index + 1
            var begin = (old_strain if hdr else state.eps_c) / h.xm
            var point = KikuchiAikenReversal(begin, 0.0, h.committed.q2, 0.0, 1.0)
            if index == 1:
                point.b = _reversal_b(
                    definition, h, hdr, abs(old_strain), abs(state.eps_c), threshold
                )
            else:
                ref old = h.reversals[index - 1]
                point.end = old.begin
                if old.b != 0.0 and point.end * begin <= 0.0:
                    point.b = _reversal_b(
                        definition, h, hdr, abs(old_strain), abs(state.eps_c), threshold
                    )
                var dx = direction * (point.end - begin)
                point.alpha = (
                    old.alpha
                    * _loop_value(h.a, old.b, h.c, dx, 2.0)
                    / _loop_value(h.a, point.b, h.c, dx, 2.0)
                )
            if index == len(h.reversals):
                h.reversals.append(point)
            else:
                h.reversals[index] = point
            h.trial.index = index
        if magnitude == h.trial.maximum_strain:
            h.trial.index = 0
        else:
            while h.trial.index >= 2:
                ref point = h.reversals[h.trial.index]
                if (x - point.begin) * (x - point.end) <= 0.0:
                    break
                h.trial.index -= 1

    var sign = 1.0 if strain > 0.0 else -1.0
    var x_abs = sign * x
    var fm_signed = sign * h.fm
    var q1: Float64
    var t1: Float64
    if hdr:
        q1 = 0.5 * (1.0 - h.u) * fm_signed * (x_abs + _pow(x_abs, h.n))
        t1 = 0.5 * (1.0 - h.u) * h.stiffness * (1.0 + h.n * _pow(x_abs, h.n - 1.0))
    else:
        q1 = (1.0 - h.u) * fm_signed * ((1.0 - h.p) * x_abs + h.p * _pow(x_abs, h.n))
        t1 = (1.0 - h.u) * h.stiffness * ((1.0 - h.p) + h.p * h.n * _pow(x_abs, h.n - 1.0))
    ref point = h.reversals[h.trial.index]
    var dx = 1.0 + direction * x
    var t2: Float64
    if h.trial.index <= 1:
        var force_sign = -direction if h.trial.index == 0 else direction
        h.trial.q2 = (
            h.u * (force_sign * h.fm) * _loop_value(h.a, point.b, h.c, 1.0 + force_sign * x, 1.0)
        )
        t2 = h.u * h.stiffness * _loop_tangent(h.a, point.b, h.c, dx)
    else:
        dx = direction * (x - point.begin)
        h.trial.q2 = point.q2 + point.alpha * h.u * (direction * h.fm) * _loop_value(
            h.a, point.b, h.c, dx, 2.0
        )
        t2 = point.alpha * h.u * h.stiffness * _loop_tangent(h.a, point.b, h.c, dx)
    var force = q1 + h.trial.q2
    var stiffness = t1 + t2
    if hdr:
        force *= area
        if h.trial.elastic:
            stiffness = kikuchi_aiken_initial(definition) * height / area
        stiffness = stiffness * area / height
    elif h.trial.elastic:
        stiffness = kikuchi_aiken_initial(definition)
    state.sig_t = force * rf
    state.tangent_t = stiffness * rs


def _hdr_modulus(kind: Int, gm: Float64) -> Float64:
    if kind == 1:
        if gm < 1.15:
            return (0.68358 * _pow(gm, -0.39964)) * 1e6
        return (1.10103 - 0.61946 * gm + 0.22047 * gm * gm - 0.022191 * gm * gm * gm) * 1e6
    elif kind == 2:
        if gm < 1.1:
            return (0.67148 * _pow(gm, -0.41264)) * 1e6
        return (0.99225 - 0.45820 * gm + 0.14236 * gm * gm - 0.011238 * gm * gm * gm) * 1e6
    elif kind == 3:
        if gm < 2.0:
            return (0.38073 * _pow(gm, -0.42052)) * 1e6
        return (0.46499 - 0.12723 * gm + 0.0184823 * gm * gm) * 1e6
    elif kind == 4:
        if gm < 2.0:
            return (0.40132 * _pow(gm, -0.39224)) * 1e6
        return (0.53123 - 0.18673 * gm + 0.037003 * gm * gm) * 1e6
    elif kind == 5:
        if gm < 2.0:
            return (0.32669 * _pow(gm, -0.34317)) * 1e6
        return (0.50315 - 0.23474 * gm + 0.069144 * gm * gm - 0.0065894 * gm * gm * gm) * 1e6
    else:
        if gm < 2.0:
            return (0.33433 * _pow(gm, -0.34538)) * 1e6
        return (0.49000 - 0.21014 * gm + 0.057652 * gm * gm - 0.0046475 * gm * gm * gm) * 1e6


def _hdr_damping(kind: Int, gm: Float64) -> Float64:
    if kind == 1:
        return 0.23834 - 0.028108 * gm + 0.000087664 * gm * gm
    elif kind == 2:
        return 0.21907 - 0.021302 * gm - 0.0013313 * gm * gm
    elif kind == 3:
        return 0.22184 + 0.0059574 * gm - 0.0072693 * gm * gm + 0.0014267 * gm * gm * gm
    elif kind == 4:
        return 0.18932 + 0.010906 * gm - 0.007593 * gm * gm
    elif kind == 5:
        return 0.18872 - 0.028833 * gm + 0.0070127 * gm * gm - 0.00073321 * gm * gm * gm
    else:
        return 0.18956 - 0.05284 * gm + 0.019156 * gm * gm - 0.0028118 * gm * gm * gm


def _hdr_u(kind: Int, gm: Float64) -> Float64:
    if kind == 1:
        return 0.44236 - 0.062943 * gm - 0.0037571 * gm * gm
    elif kind == 2:
        return 0.44226 - 0.091218 * gm + 0.0030028 * gm * gm
    elif kind == 3:
        return 0.42715 - 0.041644 * gm + 0.0070867 * gm * gm - 0.0019158 * gm * gm * gm
    elif kind == 4:
        return 0.36558 - 0.0021387 * gm - 0.013006 * gm * gm
    elif kind == 5:
        return 0.40097 - 0.12992 * gm + 0.038851 * gm * gm - 0.0052934 * gm * gm * gm
    else:
        return 0.38928 - 0.15678 * gm + 0.05432 * gm * gm - 0.0077259 * gm * gm * gm


def _hdr_n(kind: Int, gm: Float64) -> Float64:
    if kind == 1:
        if gm < 1.5:
            return 1.0
        return 0.91173 - 0.59184 * gm + 0.43379 * gm * gm
    elif kind == 2:
        if gm < 1.5:
            return 1.0
        return 2.10973 - 1.6166 * gm + 0.58452 * gm * gm
    elif kind == 3:
        if gm < 2.0:
            return 1.0
        return 0.20924 + 0.39538 * gm
    elif kind == 4:
        if gm < 2.0:
            return 1.0
        return -0.842 + 0.921 * gm
    elif kind == 5:
        if gm < 2.0:
            return 1.0
        return 0.26386 + 0.19679 * gm + 0.085685 * gm * gm
    else:
        if gm < 2.0:
            return 1.0
        return 1.86072 - 1.135 * gm + 0.35232 * gm * gm
