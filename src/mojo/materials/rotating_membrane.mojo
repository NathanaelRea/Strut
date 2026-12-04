from std.collections import Array
from std.math import acos, asin, cos, pow, sin, sqrt

from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_commit,
    uniaxial_revert_trial,
    uniaxial_set_trial_strain,
)

comptime MembraneVector = SIMD[DType.float64, 4]
comptime MembraneTangent = Array[Float64, 9]


@fieldwise_init
struct SmearedSteelInput(ImplicitlyCopyable, Movable):
    var steel1: Int
    var steel2: Int
    var ratio1: Float64
    var ratio2: Float64
    var angle: Float64


@fieldwise_init
struct RotatingConcreteInput(ImplicitlyCopyable, Movable):
    var concrete: Int
    var crack_strain: Float64
    var peak_strain: Float64
    var damage_coefficient: Float64
    var damage_exponent: Float64


def principal_membrane_strains(strain: MembraneVector) -> MembraneVector:
    var mean = 0.5 * (strain[0] + strain[1])
    var difference = strain[0] - strain[1]
    var shear = strain[2]
    var radius = sqrt(difference * difference + shear * shear)
    var theta = 0.0
    if difference != 0.0 or shear != 0.0:
        var cosine_angle = acos(difference / radius)
        var sine_angle = asin(shear / radius)
        if cosine_angle <= 3.1415926535 / 2.0 + 1e-7:
            theta = 0.5 * sine_angle
        else:
            theta = 0.5 * (cosine_angle if sine_angle >= 0.0 else -cosine_angle)
    return MembraneVector(mean + 0.5 * radius, mean - 0.5 * radius, 0.0, theta)


def _rotate_tangent(rotation: MembraneTangent, tangent: MembraneTangent) -> MembraneTangent:
    var result = MembraneTangent(fill=0.0)
    for i in range(3):
        for j in range(3):
            for x in range(3):
                for y in range(3):
                    result[3 * i + j] += (
                        rotation[3 * x + i] * tangent[3 * x + y] * rotation[3 * y + j]
                    )
    return result^


def _strain_rotation(theta: Float64) -> MembraneTangent:
    var c = cos(theta)
    var s = sin(theta)
    var cc = c * c
    var ss = s * s
    var sc = s * c
    return [cc, ss, sc, ss, cc, -sc, -2.0 * sc, 2.0 * sc, cc - ss]


def _rebar_direction(angle: Float64) -> MembraneVector:
    if angle == 0.0:
        return MembraneVector(1.0, 0.0, 0.0, 0.0)
    if angle == 90.0:
        return MembraneVector(0.0, 1.0, 0.0, 0.0)
    var radians = angle * 4.0 * 1.5707963267948966 / 360.0
    var c = cos(radians)
    var s = sin(radians)
    return MembraneVector(c * c, s * s, c * s, 0.0)


def _rebar_tangent(
    angle: Float64, direction: MembraneVector, stiffness: Float64, initial: Bool
) -> MembraneTangent:
    var tangent = MembraneTangent(fill=0.0)
    if angle == 0.0:
        tangent[0] = stiffness
    elif angle == 90.0:
        tangent[4] = stiffness
    else:
        var c4 = direction[0] * direction[0] * stiffness
        var s4 = direction[1] * direction[1] * stiffness
        var c3s = direction[0] * direction[2] * stiffness
        var c2s2 = direction[0] * direction[1] * stiffness
        var cs3 = direction[1] * direction[2] * stiffness
        if initial:
            tangent = [c4, c3s, c2s2, c3s, c2s2, cs3, c2s2, cs3, s4]
        else:
            tangent = [c4, c2s2, c3s, c3s, s4, 0.0, c2s2, cs3, c3s]
    return tangent^


struct RotatingMembranePoint(ImplicitlyCopyable, Movable):
    var steel: Optional[SmearedSteelInput]
    var concrete: Optional[RotatingConcreteInput]
    var plane_rebar_angle: Optional[Float64]
    var weight: Float64
    var first: UniMaterialDef
    var second: UniMaterialDef
    var first_state: UniMaterialState
    var second_state: UniMaterialState
    var cracked: Bool
    var committed_high: Float64
    var committed_low: Float64
    var trial_high: Float64
    var trial_low: Float64

    def __init__(
        out self,
        first: UniMaterialDef,
        second: UniMaterialDef,
        weight: Float64,
        steel: Optional[SmearedSteelInput],
        concrete: Optional[RotatingConcreteInput],
        plane_rebar_angle: Optional[Float64] = None,
    ):
        self.steel = steel
        self.concrete = concrete
        self.plane_rebar_angle = plane_rebar_angle
        self.weight = weight
        self.first = first.copy()
        self.second = second.copy()
        self.first_state = UniMaterialState(first)
        self.second_state = UniMaterialState(second)
        self.cracked = False
        self.committed_high = 0.0
        self.committed_low = 0.0
        self.trial_high = 0.0
        self.trial_low = 0.0

    def __init__(out self, *, copy: Self):
        self.steel = copy.steel
        self.concrete = copy.concrete
        self.plane_rebar_angle = copy.plane_rebar_angle
        self.weight = copy.weight
        self.first = copy.first.copy()
        self.second = copy.second.copy()
        self.first_state = copy.first_state.copy()
        self.second_state = copy.second_state.copy()
        self.cracked = copy.cracked
        self.committed_high = copy.committed_high
        self.committed_low = copy.committed_low
        self.trial_high = copy.trial_high
        self.trial_low = copy.trial_low

    def commit(mut self):
        uniaxial_commit(self.first_state)
        uniaxial_commit(self.second_state)
        if self.trial_high - self.trial_low != self.committed_high - self.committed_low:
            self.committed_high = self.trial_high
            self.committed_low = self.trial_low
        else:
            self.trial_high = self.committed_high
            self.trial_low = self.committed_low

    def revert(mut self):
        uniaxial_revert_trial(self.first_state)
        uniaxial_revert_trial(self.second_state)
        self.trial_high = self.committed_high
        self.trial_low = self.committed_low

    def initial(self) -> MembraneTangent:
        var e1 = uni_mat_initial_tangent(self.first)
        if self.plane_rebar_angle:
            var angle = self.plane_rebar_angle.value()
            return _rebar_tangent(angle, _rebar_direction(angle), e1, True)
        var e2 = uni_mat_initial_tangent(self.second)
        var in_plane = MembraneTangent(fill=0.0)
        if self.steel:
            ref steel = self.steel.value()
            in_plane[0] = steel.ratio1 * e1
            in_plane[4] = steel.ratio2 * e2
            var global_tangent = _rotate_tangent(_strain_rotation(steel.angle), in_plane)
            global_tangent[8] += 1.0e-5
            return global_tangent^
        var nu = 0.2
        var multiplier = 1.0 / (1.0 - nu * nu)
        in_plane[0] = e1 * multiplier
        in_plane[1] = e1 * nu * multiplier
        in_plane[3] = e2 * nu * multiplier
        in_plane[4] = e2 * multiplier
        in_plane[8] = e1 / (2.0 * (1.0 + nu))
        return in_plane^

    def trial(mut self, strain: MembraneVector, mut tangent: MembraneTangent) -> MembraneVector:
        if self.plane_rebar_angle:
            var angle = self.plane_rebar_angle.value()
            var direction = _rebar_direction(angle)
            var axial = (
                direction[0] * strain[0] + direction[1] * strain[1] + direction[2] * strain[2]
            )
            uniaxial_set_trial_strain(self.first, self.first_state, axial)
            tangent = _rebar_tangent(angle, direction, self.first_state.tangent_t, False)
            return self.first_state.sig_t * direction
        var principal = principal_membrane_strains(strain)
        var e1 = principal[0]
        var e2 = principal[1]
        var theta = principal[3]
        var ratio1 = 1.0
        var ratio2 = 1.0
        var nu1 = 0.0
        var nu2 = 0.0
        var damage = 1.0
        var multiplier = 1.0
        if self.steel:
            ref steel = self.steel.value()
            var rotation = _strain_rotation(steel.angle - theta)
            e1 = rotation[0] * principal[0] + rotation[1] * principal[1]
            e2 = rotation[3] * principal[0] + rotation[4] * principal[1]
            theta = steel.angle
            ratio1 = steel.ratio1
            ratio2 = steel.ratio2
        else:
            ref concrete = self.concrete.value()
            var ec = concrete.peak_strain
            if e1 <= ec or e2 <= ec or e1 >= concrete.crack_strain or e2 >= concrete.crack_strain:
                self.cracked = True
            if not self.cracked:
                nu1 = 0.2
                nu2 = 0.2
                if e2 <= ec / 2.0:
                    var q = 2.0 * e2 / ec - 1.0
                    nu1 = min(0.2 * (1.0 + 1.5 * q * q), 0.5)
                if e1 <= ec / 2.0:
                    var q = 2.0 * e1 / ec - 1.0
                    nu2 = min(0.2 * (1.0 + 1.5 * q * q), 0.5)
            multiplier = 1.0 / (1.0 - nu1 * nu2)
            e1 = multiplier * principal[0] + nu1 * multiplier * principal[1]
            e2 = nu2 * multiplier * principal[0] + multiplier * principal[1]
            self.trial_high = max(self.committed_high, max(e1, e2))
            self.trial_low = min(self.committed_low, min(e1, e2))
            var range = abs((self.trial_high - self.trial_low) / ec)
            damage = 1.0 / (
                1.0 + concrete.damage_coefficient * pow(range, concrete.damage_exponent)
            )
        uniaxial_set_trial_strain(self.first, self.first_state, e1)
        uniaxial_set_trial_strain(self.second, self.second_state, e2)
        var stress1 = damage * ratio1 * self.first_state.sig_t
        var stress2 = damage * ratio2 * self.second_state.sig_t
        var modulus1 = damage * ratio1 * self.first_state.tangent_t
        var modulus2 = damage * ratio2 * self.second_state.tangent_t
        var shear = 0.0
        if self.concrete:
            var delta_strain = self.first_state.eps_t - self.second_state.eps_t
            var delta_stress = stress1 - stress2
            if abs(delta_strain) <= 2.22e-16 or abs(delta_stress) <= 2.22e-16:
                shear = 1.0e-5 if abs(modulus1) < 2.22e-16 and abs(
                    modulus2
                ) < 2.22e-16 else modulus1 * modulus2 / (
                    modulus1 * (1.0 + nu1) + modulus2 * (1.0 + nu2)
                )
            else:
                shear = 0.5 * delta_stress / delta_strain
            shear = max(0.01 * uni_mat_initial_tangent(self.first) / (2.0 * 1.2), shear)
        var in_plane: MembraneTangent = [
            modulus1 * multiplier,
            modulus1 * nu1 * multiplier,
            0.0,
            modulus2 * nu2 * multiplier,
            modulus2 * multiplier,
            0.0,
            0.0,
            0.0,
            shear,
        ]
        var rotation = _strain_rotation(theta)
        tangent = _rotate_tangent(rotation, in_plane)
        return MembraneVector(
            rotation[0] * stress1 + rotation[3] * stress2,
            rotation[1] * stress1 + rotation[4] * stress2,
            rotation[2] * stress1 + rotation[5] * stress2,
            0.0,
        )
