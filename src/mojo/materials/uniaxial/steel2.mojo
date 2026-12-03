from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from simd_math import pow_nonneg


@fieldwise_init
struct Steel2Curve(ImplicitlyCopyable):
    var reversal_strain: Float64
    var reversal_stress: Float64
    var intersection_strain: Float64
    var intersection_stress: Float64
    var plastic_strain: Float64

    def evaluate(self, mat: UniMaterialDefinition, eps: Float64) -> SIMD[DType.float64, 2]:
        var xi = abs((self.plastic_strain - self.intersection_strain) / (mat.p0 / mat.p1))
        var exponent = mat.p3 * (1 - mat.p4 * xi / (mat.p5 + xi))
        var width = self.intersection_strain - self.reversal_strain
        var ratio = (eps - self.reversal_strain) / width
        var base = 1 + pow_nonneg(abs(ratio), exponent)
        var root = pow_nonneg(base, 1 / exponent)
        var height = self.intersection_stress - self.reversal_stress
        return SIMD[DType.float64, 2](
            (mat.p2 * ratio + (1 - mat.p2) * ratio / root) * height + self.reversal_stress,
            (mat.p2 + (1 - mat.p2) / (base * root)) * height / width,
        )


struct Steel2History(ImplicitlyCopyable):
    var tension: Steel2Curve
    var compression: Steel2Curve
    var active: Steel2Curve
    var maximum: Float64
    var minimum: Float64
    var direction: Int

    def __init__(out self, fy: Float64, modulus: Float64):
        self.maximum = fy / modulus
        self.minimum = -self.maximum
        self.tension = Steel2Curve(0, 0, self.maximum, fy, self.maximum)
        self.compression = Steel2Curve(0, 0, self.minimum, -fy, self.minimum)
        self.active = Steel2Curve(0, 0, 0, 0, 0)
        self.direction = 0


def steel2_set_trial(mat: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64):
    ref h = state.steel2[1]
    h = state.steel2[0]
    var eps = strain + mat.p10 / mat.p1
    var increment = eps - state.eps_c
    state.eps_t = eps
    if abs(increment) < 2.220446049250313e-15:
        state.sig_t = state.sig_c
        state.tangent_t = state.tangent_c
        return
    var tensile = increment > 0
    var direction = 1 if tensile else -1
    if h.direction == 0:
        h.active = h.tension if tensile else h.compression
    elif direction != h.direction:
        var incoming = h.tension if tensile else h.compression
        var yield_strain = mat.p0 / mat.p1
        var small_reversal = (
            abs(eps - h.active.reversal_strain) <= 0.5 * yield_strain
            and state.tangent_c >= 0.99 * mat.p1
        )
        var reuse = False
        if small_reversal:
            var previous = incoming.evaluate(mat, state.eps_c)[0]
            reuse = state.sig_c <= previous if tensile else state.sig_c >= previous
        else:
            if tensile:
                h.compression = h.active
            else:
                h.tension = h.active
        if reuse:
            h.active = incoming
        else:
            if tensile:
                h.minimum = min(h.minimum, state.eps_c)
            else:
                h.maximum = max(h.maximum, state.eps_c)
            var extent = max(h.maximum, -h.minimum)
            var amplitude = mat.p8 if tensile else mat.p6
            var threshold = mat.p9 if tensile else mat.p7
            var shift = 1 + amplitude * max(0.0, extent / (threshold * yield_strain) - 1)
            var target_strain = Float64(direction) * yield_strain * shift
            var target_stress = Float64(direction) * mat.p0 * shift
            var hardening = mat.p2 * mat.p1
            var intersection = (
                target_stress - hardening * target_strain - state.sig_c + mat.p1 * state.eps_c
            ) / (mat.p1 - hardening)
            h.active = Steel2Curve(
                state.eps_c,
                state.sig_c,
                intersection,
                target_stress + hardening * (intersection - target_strain),
                h.maximum if tensile else h.minimum,
            )
    h.direction = direction
    var response = h.active.evaluate(mat, eps)
    if (response[0] - state.sig_c) / increment > mat.p1:
        state.sig_t = state.sig_c + mat.p1 * increment
        state.tangent_t = mat.p1
    else:
        state.sig_t = response[0]
        state.tangent_t = response[1]
