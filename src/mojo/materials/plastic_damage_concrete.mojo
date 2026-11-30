from std.math import exp, sqrt
from materials.j2_plasticity import J2Vector, J2Tangent

from materials.plane_stress_condensation import (
    condense_plane_stress_tangent,
    plane_stress_inverse,
    update_plane_stress_strains,
)


@fieldwise_init
struct PlasticDamageConcrete(ImplicitlyCopyable, Movable):
    var E: Float64
    var nu: Float64
    var ft: Float64
    var fc: Float64
    var beta: Float64
    var Ap: Float64
    var An: Float64
    var Bn: Float64

    def compression_factor(self) -> Float64:
        var biaxial = 1.16 * self.fc
        return sqrt(2.0) * (biaxial - self.fc) / (2.0 * biaxial - self.fc)

    def initial_tangent(self) -> J2Tangent:
        var bulk = self.E / 3.0 / (1.0 - 2.0 * self.nu)
        var shear = self.E / 2.0 / (1.0 + self.nu)
        var result = J2Tangent(fill=0.0)
        for i in range(3):
            for j in range(3):
                var identity = 1.0 if i == j else 0.0
                result[6 * i + j] = 2.0 * shear * (identity - 1.0 / 3.0) + bulk
            result[6 * (i + 3) + i + 3] = shear
        return result^


@fieldwise_init
struct ConcreteDamageHistory(ImplicitlyCopyable, Movable):
    var plastic: J2Vector
    var effective: J2Vector
    var strain: J2Vector
    var rp: Float64
    var rn: Float64
    var dp: Float64
    var dn: Float64

    def __init__(out self, mat: PlasticDamageConcrete):
        self.plastic = J2Vector(fill=0.0)
        self.effective = J2Vector(fill=0.0)
        self.strain = J2Vector(fill=0.0)
        self.rp = mat.ft / sqrt(mat.E)
        self.rn = sqrt((-mat.compression_factor() + sqrt(2.0)) * mat.fc / sqrt(3.0))
        self.dp = 0.0
        self.dn = 0.0

    def __init__(out self, *, copy: Self):
        self.plastic = copy.plastic.copy()
        self.effective = copy.effective.copy()
        self.strain = copy.strain.copy()
        self.rp = copy.rp
        self.rn = copy.rn
        self.dp = copy.dp
        self.dn = copy.dn


@fieldwise_init
struct ConcreteDamageTrial(ImplicitlyCopyable, Movable):
    var history: ConcreteDamageHistory
    var stress: J2Vector
    var tangent: J2Tangent

    def __init__(out self, *, copy: Self):
        self.history = copy.history
        self.stress = copy.stress.copy()
        self.tangent = copy.tangent.copy()


def _positive_weight(stress: Float64) -> Float64:
    if stress > 1.0e-8:
        return 1.0
    if stress < -1.0e-8:
        return 0.0
    return 0.5


def _invariants(stress: J2Vector) -> Tuple[Float64, Float64]:
    var xy = stress[0] - stress[1]
    var xz = stress[0] - stress[2]
    var yz = stress[1] - stress[2]
    var j2 = (xy * xy + xz * xz + yz * yz) / 6.0
    for i in range(3, 6):
        j2 += stress[i] * stress[i]
    return ((stress[0] + stress[1] + stress[2]) / 3.0, sqrt(2.0 / 3.0 * j2))


def _tensor_norm(stress: J2Vector) -> Float64:
    var norm = 0.0
    for i in range(6):
        norm += (1.0 if i < 3 else 2.0) * stress[i] * stress[i]
    return sqrt(norm)


def concrete_damage_trial(
    mat: PlasticDamageConcrete, committed: ConcreteDamageHistory, strain: J2Vector
) -> ConcreteDamageTrial:
    comptime TOL = 1.0e-5
    var initial = ConcreteDamageHistory(mat)
    var factor = mat.compression_factor()
    var history = committed
    history.strain = strain.copy()
    var elastic = mat.initial_tangent()
    var effective_tangent = elastic.copy()
    var increment = J2Vector(fill=0.0)
    var trial = committed.effective.copy()
    var negative = J2Vector(fill=0.0)
    for i in range(6):
        increment[i] = strain[i] - committed.strain[i]
    for i in range(6):
        var elastic_increment = 0.0
        for j in range(6):
            elastic_increment += elastic[6 * i + j] * increment[j]
        trial[i] += elastic_increment
        negative[i] = (1.0 - _positive_weight(trial[i])) * trial[i]
    history.effective = trial.copy()
    var oct = _invariants(negative)
    var compression = sqrt(sqrt(3.0) * (factor * oct[0] + oct[1]))
    if not (compression - history.rn <= TOL * initial.rn):
        var norm = _tensor_norm(trial)
        var direction = J2Vector(fill=0.0)
        var projection = 0.0
        var trial_dot_increment = 0.0
        for i in range(6):
            direction[i] = trial[i] / norm
            projection += direction[i] * increment[i]
            trial_dot_increment += trial[i] * increment[i]
        var plastic_scale = mat.beta * mat.E / norm * projection
        var scale = 1.0 - plastic_scale
        for i in range(6):
            var corrected = trial[i] * scale
            negative[i] = (1.0 - _positive_weight(corrected)) * corrected
        oct = _invariants(negative)
        compression = sqrt(sqrt(3.0) * (factor * oct[0] + oct[1]))
        if not (compression - history.rn <= TOL * initial.rn or projection <= 0.0):
            var norm_derivative = 2.0 * mat.beta * mat.E / (norm**3) * trial_dot_increment
            var scale_derivative = J2Vector(fill=0.0)
            for i in range(6):
                history.effective[i] = trial[i] * scale
                history.plastic[i] += (strain[i] - committed.plastic[i]) * plastic_scale
                var weighted_direction = 0.0
                var stress_derivative = 0.0
                for j in range(6):
                    var c = elastic[6 * i + j]
                    weighted_direction += c * (1.0 if j < 3 else 2.0) * direction[j]
                    stress_derivative += c * (-mat.beta * mat.E / (norm * norm)) * increment[j]
                scale_derivative[i] = (
                    norm_derivative * weighted_direction
                    + stress_derivative
                    - mat.beta * mat.E / norm * direction[i]
                )
            for i in range(6):
                for j in range(6):
                    effective_tangent[6 * i + j] = (
                        scale * elastic[6 * i + j] + trial[i] * scale_derivative[j]
                    )

    var positive = J2Vector(fill=0.0)
    var weights = J2Vector(fill=0.0)
    var elastic_strain = J2Vector(fill=0.0)
    for i in range(6):
        weights[i] = _positive_weight(history.effective[i])
        positive[i] = weights[i] * history.effective[i]
        negative[i] = (1.0 - weights[i]) * history.effective[i]
    var trace = positive[0] + positive[1] + positive[2]
    var energy = 0.0
    for i in range(6):
        elastic_strain[i] = (
            (1.0 + mat.nu) * positive[i] - mat.nu * trace
        ) / mat.E if i < 3 else positive[i] / elastic[6 * i + i]
        energy += positive[i] * elastic_strain[i]
    var tension = sqrt(energy)
    oct = _invariants(negative)
    compression = sqrt(sqrt(3.0) * (factor * oct[0] + oct[1]))
    var dp_slope = 0.0
    if not (tension - history.rp <= TOL * initial.rp):
        history.rp = tension
        var softening = exp(mat.Ap * (1.0 - tension / initial.rp))
        history.dp = (1.0 - initial.rp / tension * softening) * (1.0 - TOL)
        dp_slope = (mat.Ap * tension + initial.rp) / (tension * tension) * softening * (1.0 - TOL)
        if history.dp > 1.0 - TOL:
            history.dp = 1.0 - TOL
            dp_slope = 0.0
    var dn_slope = 0.0
    if not (compression - history.rn <= TOL * initial.rn):
        history.rn = compression
        var softening = exp(mat.Bn * (1.0 - compression / initial.rn))
        history.dn = (1.0 - initial.rn / compression * (1.0 - mat.An) - mat.An * softening) * (
            1.0 - TOL
        )
        dn_slope = (
            initial.rn / (compression * compression) * (1.0 - mat.An)
            + mat.An * mat.Bn / initial.rn * softening
        ) * (1.0 - TOL)
        if history.dn > 1.0 - TOL:
            history.dn = 1.0 - TOL
            dn_slope = 0.0

    var deviator = negative.copy()
    for i in range(3):
        deviator[i] -= oct[0]
    var deviator_norm = _tensor_norm(deviator)
    var dp_strain = J2Vector(fill=0.0)
    var dn_strain = J2Vector(fill=0.0)
    for i in range(6):
        var tension_gradient = 0.0 if tension <= TOL else elastic_strain[i] / tension
        var compression_gradient = 0.0
        if not (compression <= TOL):
            var mean = factor / 3.0 if i < 3 else 0.0
            var normal = 0.0 if deviator_norm <= TOL else deviator[i] / deviator_norm
            compression_gradient = (
                (3.0**0.25) / 2.0 / sqrt(factor * oct[0] + oct[1]) * (mean + normal / sqrt(3.0))
            )
        for j in range(6):
            dp_strain[j] += weights[i] * effective_tangent[6 * i + j] * tension_gradient
            dn_strain[j] += (1.0 - weights[i]) * effective_tangent[6 * i + j] * compression_gradient
    var stress = J2Vector(fill=0.0)
    var tangent = J2Tangent(fill=0.0)
    for i in range(6):
        stress[i] = (1.0 - history.dp) * positive[i] + (1.0 - history.dn) * negative[i]
        for j in range(6):
            var elastic_derivative = effective_tangent[6 * i + j]
            tangent[6 * i + j] = (
                (1.0 - history.dp) * (weights[i] * elastic_derivative)
                + (1.0 - history.dn) * ((1.0 - weights[i]) * elastic_derivative)
                - positive[i] * (dp_slope * dp_strain[j])
                - negative[i] * (dn_slope * dn_strain[j])
            )
    return ConcreteDamageTrial(history^, stress^, tangent^)


def concrete_damage_wrapped_trial(
    mat: PlasticDamageConcrete,
    committed: ConcreteDamageHistory,
    mut strain: J2Vector,
    membrane_only: Bool,
) -> ConcreteDamageTrial:
    var trial = concrete_damage_trial(mat, committed, strain)
    var inverse = plane_stress_inverse(trial.tangent, membrane_only)
    for iteration in range(21):
        if iteration > 0:
            trial = concrete_damage_trial(mat, committed, strain)
            inverse = plane_stress_inverse(trial.tangent, membrane_only)
        if update_plane_stress_strains(trial.stress, inverse, strain, membrane_only) <= 1.0e-8:
            break
    condense_plane_stress_tangent(trial.tangent, inverse, membrane_only)
    return trial^
