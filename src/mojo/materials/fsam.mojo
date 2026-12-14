# Fixed Strut Angle Model from OpenSees 3.7.1 FSAM.cpp.
from std.collections import Array
from std.ffi import external_call
from std.math import sqrt


comptime PanelVector = SIMD[DType.float64, 4]
comptime PanelMatrix = Array[PanelVector, 3]
comptime FSAM_PI = 3.1415926535


def perpendicular(angle: Float64) -> Float64:
    return angle - 0.5 * FSAM_PI if angle >= 0.0 else angle + 0.5 * FSAM_PI


def normal_direction(angle: Float64) -> PanelVector:
    var c = external_call["cos", Float64](2.0 * angle)
    var s = external_call["sin", Float64](2.0 * angle)
    return PanelVector(0.5 * (1.0 + c), 0.5 * (1.0 - c), 0.5 * s, 0.0)


def shear_direction(angle: Float64) -> PanelVector:
    var s = external_call["sin", Float64](2.0 * angle)
    return PanelVector(-s, s, external_call["cos", Float64](2.0 * angle), 0.0)


def _normal_strain(strain: PanelVector, angle: Float64) -> Float64:
    return (
        0.5 * (strain[0] + strain[1])
        + 0.5 * (strain[0] - strain[1]) * external_call["cos", Float64](2.0 * angle)
        + 0.5 * strain[2] * external_call["sin", Float64](2.0 * angle)
    )


@fieldwise_init
struct FSAMInput(ImplicitlyCopyable, Movable):
    var density: Float64
    var steel_x: Int
    var steel_y: Int
    var concrete: Int
    var steel_x_ratio: Float64
    var steel_y_ratio: Float64
    var friction: Float64
    var dowel: Float64


@fieldwise_init
struct FSAMParameters(ImplicitlyCopyable, Movable):
    var density: Float64
    var steel_x_ratio: Float64
    var steel_y_ratio: Float64
    var friction: Float64
    var dowel: Float64
    var concrete_modulus: Float64
    var concrete_peak_strain: Float64
    var cracking_strain: Float64
    var steel_x_modulus: Float64
    var steel_y_modulus: Float64

    def initial_tangent(self) -> PanelMatrix:
        return [
            PanelVector(
                self.concrete_modulus + self.steel_x_ratio * self.steel_x_modulus, 0.0, 0.0, 0.0
            ),
            PanelVector(
                0.0, self.concrete_modulus + self.steel_y_ratio * self.steel_y_modulus, 0.0, 0.0
            ),
            PanelVector(0.0, 0.0, self.concrete_modulus / 2.0, 0.0),
        ]


@fieldwise_init
struct FSAMCrack(Defaultable, ImplicitlyCopyable, Movable):
    var angle: Float64
    var compression_1: Float64
    var compression_2: Float64
    var slip: Float64
    var interlock: Float64

    def __init__(out self):
        self = FSAMCrack(10.0, 0.0, 0.0, 0.0, 0.0)


@fieldwise_init
struct FSAMResponse(ImplicitlyCopyable, Movable):
    var strain: PanelVector
    var stress: PanelVector
    var tangent: PanelMatrix
    var concrete_stress: PanelVector
    var steel_stress: PanelVector
    var material_strain: Array[Float64, 8]
    var material_stress: Array[Float64, 8]

    def __init__(out self, *, copy: Self):
        self.strain = copy.strain
        self.stress = copy.stress
        self.tangent = copy.tangent.copy()
        self.concrete_stress = copy.concrete_stress
        self.steel_stress = copy.steel_stress
        self.material_strain = copy.material_strain.copy()
        self.material_stress = copy.material_stress.copy()

    def __init__(out self, params: FSAMParameters):
        self = FSAMResponse(
            PanelVector(0.0),
            PanelVector(0.0),
            params.initial_tangent(),
            PanelVector(0.0),
            PanelVector(0.0),
            Array[Float64, 8](fill=0.0),
            Array[Float64, 8](fill=0.0),
        )


struct FSAMState(ImplicitlyCopyable, Movable):
    var params: FSAMParameters
    var crack_count: Int
    var principal_angle: Float64
    var cracks: Array[FSAMCrack, 3]
    var trial_cracks: Array[FSAMCrack, 3]
    var trial: FSAMResponse
    var committed: FSAMResponse
    var converged_stress: PanelVector
    var converged_tangent: PanelVector

    def __init__(out self, *, copy: Self):
        self.params = copy.params
        self.crack_count = copy.crack_count
        self.principal_angle = copy.principal_angle
        self.cracks = copy.cracks.copy()
        self.trial_cracks = copy.trial_cracks.copy()
        self.trial = copy.trial
        self.committed = copy.committed
        self.converged_stress = copy.converged_stress
        self.converged_tangent = copy.converged_tangent

    def __init__(out self, params: FSAMParameters):
        self.params = params
        self.crack_count = 0
        self.principal_angle = 0.0
        self.cracks = Array[FSAMCrack, 3](fill=FSAMCrack())
        self.trial_cracks = self.cracks.copy()
        self.trial = FSAMResponse(params)
        self.committed = self.trial
        self.converged_stress = PanelVector(0.0)
        self.converged_tangent = PanelVector(0.0)

    def set_strain(mut self, strain: PanelVector):
        self.trial.strain = strain
        self.trial_cracks = self.cracks.copy()
        self.trial.concrete_stress = PanelVector(0.0)
        self.trial.steel_stress = PanelVector(0.0)
        self.trial.tangent = PanelMatrix(fill=PanelVector(0.0))
        var effective = strain
        if effective[2] == 0.0:
            effective[2] = 1e-20
        var difference = effective[0] - effective[1]
        self.principal_angle = 0.5 * external_call["atan", Float64](effective[2] / difference)
        # The two normal-strain terms cancel for transverse strains below the
        # precision of the axial strain. SteelMPF uses the exact zero to
        # initialize its reversal history.
        self.trial.material_strain[0] = _normal_strain(effective, 0.0)
        self.trial.material_strain[1] = _normal_strain(effective, -0.5 * FSAM_PI)
        if self.crack_count == 0:
            var radius = (
                0.5 * effective[2] / external_call["sin", Float64](2.0 * self.principal_angle)
            )
            var mean = 0.5 * (effective[0] + effective[1])
            self.trial.material_strain[2] = mean + radius
            self.trial.material_strain[3] = mean - radius
        else:
            for i in range(1, self.crack_count + 1):
                var angle = self.cracks[i].angle
                self.trial.material_strain[2 * i + 2] = _normal_strain(effective, angle)
                self.trial.material_strain[2 * i + 3] = _normal_strain(
                    effective, perpendicular(angle)
                )
                self.trial_cracks[i].slip = -difference * external_call["sin", Float64](
                    2.0 * angle
                ) + effective[2] * external_call["cos", Float64](2.0 * angle)

    def _softening(
        self, strain: Float64, stress: Float64, min_strain: Float64
    ) -> Tuple[Float64, Float64]:
        var peak = self.params.concrete_peak_strain
        var beta = 1.0 / (1.0 + 0.27 * (-strain / peak - 0.37))
        var slope = beta * beta * 0.27 / peak
        if beta > 1.0 or strain < 0.0 or stress > 0.0:
            beta = 1.0
            slope = 0.0
        return (beta * (1.0 - 0.4 * min(min_strain / peak, 1.0)), slope)

    def _interlock(self, index: Int, normal_stress: Float64) -> Tuple[Float64, Float64, Float64]:
        ref old = self.cracks[index]
        var slip = self.trial_cracks[index].slip - old.slip
        if normal_stress > 0.0 or (normal_stress == 0.0 and slip >= 0.0):
            return (0.0, 0.0, 0.0)
        var stiffness = 0.4 * self.params.concrete_modulus
        var stress = old.interlock + stiffness * slip
        var limit = self.params.friction * normal_stress
        if slip >= 0.0 and stress > -limit:
            return (-limit, 0.0, -self.params.friction)
        if slip <= 0.0 and stress < limit:
            return (limit, 0.0, self.params.friction)
        return (stress, stiffness, 0.0)

    def _rotating_tangent(
        mut self,
        dx: Float64,
        gamma: Float64,
        stress_difference: Float64,
        k11: Float64,
        k12: Float64,
        k21: Float64,
        k22: Float64,
    ):
        # FSAM::Stage1 differentiates the principal stresses before rotating
        # the panel. Keep the individual terms when the two moduli nearly
        # cancel. A different tangent here changes later crack angles.
        var g2 = gamma * gamma
        var norm2 = dx * dx + g2
        var r = 1.0 + g2 / (dx * dx)
        var root = sqrt(r)
        var r32 = external_call["pow", Float64](r, Float64(1.5))
        var offset = 2.0 * stress_difference * g2 / external_call["pow", Float64](dx, Float64(3.0))
        var cross = root * (k12 + k21 - k22)
        var common = (r - 1.0) * k11 / r + k12 + k21
        var skew = 2.0 * r * (k12 - k21)
        ref d = self.trial.tangent
        d[0][0] = (
            (1.0 + root) * (1.0 + root) * k11 / r
            + k12
            + k21
            + k22
            + (offset - cross - 2.0 * r * k22) / r32
        ) / 4.0
        d[0][1] = (common + (-offset + skew + cross) / r32 + k22) / 4.0
        d[1][0] = (common + (-offset - skew + cross) / r32 + k22) / 4.0
        d[1][1] = (
            (root - 1.0) * (root - 1.0) * k11 / r
            + k12
            + k21
            + k22
            + (offset - cross + 2.0 * r * k22) / r32
        ) / 4.0
        var axial = dx * root
        var shear = k11 - k12 - k21 + k22
        var mixed = root * (k11 + k12 - k21 - k22)
        var change = 2.0 * stress_difference / (norm2 * root)
        d[0][2] = (
            gamma
            * (-change + k11 / axial - k12 / axial + k21 / axial - k22 / axial + dx * shear / norm2)
            / 4.0
        )
        d[1][2] = (
            gamma
            * (change + k11 / axial - k12 / axial + k21 / axial - k22 / axial - dx * shear / norm2)
            / 4.0
        )
        var rotation = 2.0 * stress_difference * g2 - 2.0 * stress_difference * norm2
        var denom = 4.0 * external_call["pow", Float64](dx, Float64(4.0)) * r32
        d[2][0] = gamma * (rotation + dx * norm2 * (k11 - k12 - k21 + mixed + k22) / root) / denom
        d[2][1] = gamma * (-rotation + dx * norm2 * (-k11 + k12 + k21 + mixed - k22) / root) / denom
        d[2][2] = (2.0 * dx * stress_difference + g2 * root * shear) / (4.0 * norm2 * root)

    def _fixed_tangent(
        mut self,
        index: Int,
        angle: Float64,
        k11: Float64,
        k12: Float64,
        k21: Float64,
        k22: Float64,
        slip: Float64,
        friction: Float64,
    ):
        # FSAM::Stage2 and Stage3 use expanded derivatives. Preserve their
        # evaluation order, including the asymmetric interlock contributions.
        var c = external_call["cos", Float64](angle)
        var s = external_call["sin", Float64](angle)
        var c2 = external_call["cos", Float64](2.0 * angle)
        var s2 = external_call["sin", Float64](2.0 * angle)
        var c4 = external_call["cos", Float64](4.0 * angle)
        var s4 = external_call["sin", Float64](4.0 * angle)
        var cc = c * c
        var ss = s * s
        var ccc = external_call["pow", Float64](c, Float64(3.0))
        var sss = external_call["pow", Float64](s, Float64(3.0))
        var axial = 4.0 * slip + 3.0 * k11 + k12 + k21 + 3.0 * k22
        var skew = (-4.0 * slip + k11 - k12 - k21 + k22) * c4
        var shear = (4.0 * slip - k11 + k12 + k21 - k22) * c2
        var coupling = 2.0 * friction * (k11 - k12) * s2
        var d = PanelMatrix(fill=PanelVector(0.0))
        d[0][0] = (
            axial
            + 4.0 * (k11 - k22) * c2
            + skew
            - 4.0 * friction * (k11 + k12 + (k11 - k12) * c2) * s2
        ) / 8.0
        d[0][1] = (
            k12 * external_call["pow", Float64](c, Float64(4.0))
            - 2.0 * friction * k12 * ccc * s
            + (-4.0 * slip + k11 + k22) * cc * ss
            - 2.0 * friction * k11 * c * sss
            + k21 * external_call["pow", Float64](s, Float64(4.0))
        )
        d[0][2] = -(s2 * (-k11 + k12 - k21 + k22 + shear + coupling)) / 4.0
        d[1][0] = (
            4.0 * k12 * sss * (2.0 * friction * c + s)
            - 4.0 * slip * (s2 * s2)
            + 4.0 * cc * (k21 * cc + (k11 + k22) * ss + friction * k11 * s2)
        ) / 4.0
        d[1][1] = (
            axial
            + 4.0 * (-k11 + k22) * c2
            + skew
            + 4.0 * friction * (k11 + k12) * s2
            + 2.0 * friction * (-k11 + k12) * s4
        ) / 8.0
        d[1][2] = s2 * (k11 - k12 + k21 - k22 + shear + coupling) / 4.0
        d[2][0] = (
            friction * k11 * cc * c2
            + (k11 - k21) * ccc * s
            + friction * k12 * c2 * ss
            + (k12 - k22) * c * sss
            - slip * s4 / 2.0
        )
        d[2][1] = (
            friction * k12 * cc * c2
            + (k12 - k22) * ccc * s
            + friction * k11 * c2 * ss
            + (k11 - k21) * c * sss
            + slip * s4 / 2.0
        )
        # The first crack uses the second crack's angle in the interlock
        # contribution to the shear diagonal once both cracks exist.
        var shear_cos = (
            external_call["cos", Float64](2.0 * self.cracks[2].angle) if self.crack_count == 2
            and index == 1 else c2
        )
        d[2][2] = (
            slip * (shear_cos * shear_cos)
            + (k11 - k12 - k21 + k22) * cc * ss
            + friction * (k11 - k12) * s4 / 4.0
            + self.params.steel_y_ratio * (self.params.dowel * self.params.steel_y_modulus)
        )
        for row in range(3):
            self.trial.tangent[row] += d[row]

    def _add_strut(
        mut self,
        index: Int,
        tangent_1: Float64,
        tangent_2: Float64,
    ):
        var k = 2 * index + 2
        var strain_1 = self.trial.material_strain[k]
        var strain_2 = self.trial.material_strain[k + 1]
        var stress_1 = self.trial.material_stress[k]
        var stress_2 = self.trial.material_stress[k + 1]
        var min_1 = min(strain_1, self.cracks[index].compression_1)
        var min_2 = min(strain_2, self.cracks[index].compression_2)
        self.trial_cracks[index].compression_1 = min_1
        self.trial_cracks[index].compression_2 = min_2
        var beta_1 = self._softening(strain_2, stress_1, min_2)
        var beta_2 = self._softening(strain_1, stress_2, min_1)
        var softened_1 = beta_1[0] * stress_1
        var softened_2 = beta_2[0] * stress_2
        var angle = self.principal_angle if index == 0 else self.cracks[index].angle
        var n1 = normal_direction(angle)
        var n2 = PanelVector(n1[1], n1[0], -n1[2], 0.0)
        var shear = shear_direction(angle)
        var d1 = beta_1[0] * tangent_1 * n1 + beta_1[1] * stress_1 * n2
        var d2 = beta_2[1] * stress_2 * n1 + beta_2[0] * tangent_2 * n2
        var rotation = PanelVector(0.0)
        var slip_stress = 0.0
        if index == 0:
            var difference = self.trial.strain[0] - self.trial.strain[1]
            var gamma = self.trial.strain[2]
            if gamma == 0.0:
                gamma = 1e-20
            rotation = PanelVector(-gamma, gamma, difference, 0.0) / (
                2.0 * (difference * difference + gamma * gamma)
            )
        else:
            var interlock = self._interlock(index, softened_1)
            slip_stress = interlock[0]
            self.trial_cracks[index].interlock = slip_stress
            if self.crack_count == 2:
                # The two-strut model uses only the compression direction of each
                # strut in the stress resultant and its linearization.
                softened_1 = 0.0
            self._fixed_tangent(
                index,
                angle,
                0.0 if self.crack_count == 2 else beta_1[0] * tangent_1,
                0.0 if self.crack_count == 2 else beta_1[1] * stress_1,
                beta_2[1] * stress_2,
                beta_2[0] * tangent_2,
                interlock[1],
                interlock[2],
            )

        var mean_stress = 0.5 * (softened_1 + softened_2)
        var half_difference = 0.5 * (softened_1 - softened_2)
        var normal_stress = half_difference * shear[2]
        var shear_stress = half_difference * shear[1]
        self.trial.concrete_stress += PanelVector(
            mean_stress + normal_stress - slip_stress * shear[1],
            mean_stress - normal_stress + slip_stress * shear[1],
            shear_stress + slip_stress * shear[2],
            0.0,
        )
        if index != 0:
            return
        if self.trial.strain[0] != self.trial.strain[1]:
            self._rotating_tangent(
                self.trial.strain[0] - self.trial.strain[1],
                self.trial.strain[2] if self.trial.strain[2] != 0.0 else 1e-20,
                softened_1 - softened_2,
                beta_1[0] * tangent_1,
                beta_1[1] * stress_1,
                beta_2[1] * stress_2,
                beta_2[0] * tangent_2,
            )
            return
        for row in range(3):
            self.trial.tangent[row] += (
                n1[row] * d1 + n2[row] * d2 + (softened_1 - softened_2) * shear[row] * rotation
            )

    def set_response(mut self, tangent: Array[Float64, 8]):
        if self.crack_count == 0:
            self._add_strut(0, tangent[2], tangent[3])
        else:
            self._add_strut(1, tangent[4], tangent[5])

        var rho_x = self.params.steel_x_ratio
        var rho_y = self.params.steel_y_ratio
        var steel_x = rho_x * self.trial.material_stress[0]
        var steel_y = rho_y * self.trial.material_stress[1]
        var mean_steel = 0.5 * (steel_x + steel_y)
        var half_difference = 0.5 * (steel_x - steel_y)
        self.trial.steel_stress[0] = mean_steel + half_difference
        self.trial.steel_stress[1] = mean_steel - half_difference
        var kx = rho_x * tangent[0]
        var ky = rho_y * tangent[1]
        self.trial.tangent[0][0] += (4.0 * (kx - ky) + (kx + ky) * 4.0) / 8.0
        self.trial.tangent[1][1] += ((-4.0 * kx + 4.0 * ky) + (kx + ky) * 4.0) / 8.0
        if self.crack_count == 2:
            self._add_strut(2, tangent[6], tangent[7])
        var dowel = self.params.dowel * self.params.steel_y_modulus * self.trial.strain[2]
        self.trial.steel_stress[2] = Float64(self.crack_count) * (rho_y * dowel)
        self.trial.stress = self.trial.concrete_stress + self.trial.steel_stress
        var strain = self.trial.strain
        if self.crack_count == 0 and strain[0] == 0.0 and strain[1] == 0.0 and strain[2] == 0.0:
            self.trial.tangent = self.params.initial_tangent()

    def try_first_crack(mut self) -> Bool:
        var first = self.trial.material_strain[2]
        var second = self.trial.material_strain[3]
        if max(first, second) < self.params.cracking_strain:
            return False
        self.crack_count = 1
        self.cracks[1] = self.trial_cracks[0]
        self.cracks[1].angle = self.principal_angle if first >= second else perpendicular(
            self.principal_angle
        )
        return True

    def try_second_crack(mut self, cyclic_cracking_strain: Float64) -> Bool:
        if self.trial.material_strain[5] < cyclic_cracking_strain:
            return False
        self.crack_count = 2
        self.cracks[2].angle = perpendicular(self.cracks[1].angle)
        return True

    def revert(mut self):
        # OpenSees restores interlock and the second-crack criterion here.
        # Stress, tangent and strain are replaced by the next trial update.
        for i in range(1, 3):
            self.trial_cracks[i].slip = self.cracks[i].slip
            self.trial_cracks[i].interlock = self.cracks[i].interlock
        self.trial.material_strain[5] = self.committed.material_strain[5]
