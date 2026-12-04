from elements.joint_material_response import joint_uniaxial_response, joint_uniaxial_commit_energy
from std.math import hypot
from std.os import abort
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_commit,
    uniaxial_revert_trial,
    uniaxial_set_trial_strain,
    uniaxial_set_trial_strain_rate,
)


@fieldwise_init
struct BeamGTParameters(Copyable, Movable):
    var hinge_i: Float64
    var hinge_j: Float64
    var shear_hinge: Float64
    var shear_factor: Float64


comptime BeamGTVec = SIMD[DType.float64, 4]


struct BeamGT(Copyable, Movable):
    var parameters: BeamGTParameters
    var length: Float64
    var c: Float64
    var s: Float64
    var materials: List[UniMaterialDef]
    var states: List[UniMaterialState]
    var deformation: BeamGTVec
    var committed_deformation: BeamGTVec
    var shear_energy: Float64
    var displacement: List[Float64]
    var committed_displacement: List[Float64]

    def __init__(
        out self,
        parameters: BeamGTParameters,
        dx: Float64,
        dy: Float64,
        flexure: UniMaterialDef,
        shear: UniMaterialDef,
        axial: UniMaterialDef,
    ):
        self.length = hypot(dx, dy)
        if self.length <= 0.0:
            abort("BeamGT requires distinct node coordinates")
        self.c = dx / self.length
        self.s = dy / self.length
        self.parameters = parameters.copy()
        self.materials = [flexure.copy(), flexure.copy(), shear.copy(), axial.copy()]
        self.states = []
        for mat in self.materials:
            self.states.append(UniMaterialState(mat))
        self.deformation = BeamGTVec(0.0)
        self.committed_deformation = BeamGTVec(0.0)
        self.shear_energy = 0.0
        self.displacement = List[Float64](length=6, fill=0.0)
        self.committed_displacement = self.displacement.copy()

    def flexural_tangent(self, initial: Bool) -> BeamGTVec:
        var ei = uni_mat_initial_tangent(self.materials[0])
        var ga = uni_mat_initial_tangent(self.materials[2])
        var shear = self.parameters.shear_factor * 1.2 / (self.length * ga)
        var hi = 0.0
        var hj = 0.0
        if not initial:
            var ri = self.states[0].tangent_t / ei
            var rj = self.states[1].tangent_t / ei
            var rs = self.states[2].tangent_t / ga
            hi = (1.0 - ri) * self.parameters.hinge_i / (ri * ei)
            hj = (1.0 - rj) * self.parameters.hinge_j / (rj * ei)
            shear += (
                (1.0 - rs) * self.parameters.shear_hinge / (rs * ga * self.length * self.length)
            )
        var f11 = self.length / (3.0 * ei) + hi + shear
        var f22 = self.length / (3.0 * ei) + hj + shear
        var f12 = -self.length / (6.0 * ei) + shear
        var det = f11 * f22 - f12 * f12
        return BeamGTVec(f22 / det, -f12 / det, -f12 / det, f11 / det)

    def update(mut self, u: List[Float64]):
        var k = self.flexural_tangent(False)
        var delta = List[Float64](length=6, fill=0.0)
        for i in range(6):
            delta[i] = u[i] - self.committed_displacement[i]
        var lateral = -self.s * (delta[0] - delta[3]) + self.c * (delta[1] - delta[4])
        var x = 1.0 / self.length
        var a = (k[0] + 2.0 * k[1] + k[3]) * x * x
        var b = (k[0] + k[1]) * x
        var c = (k[1] + k[3]) * x
        var moment_i = b * lateral + k[0] * delta[2] + k[1] * delta[5]
        var moment_j = c * lateral + k[1] * delta[2] + k[3] * delta[5]
        var shear = a * lateral + b * delta[2] + c * delta[5]
        self.deformation[0] += moment_i / self.states[0].tangent_t
        self.deformation[1] += moment_j / self.states[1].tangent_t
        self.deformation[2] += shear / self.states[2].tangent_t
        self.deformation[3] = (
            self.c * u[3] + self.s * u[4] - (self.c * u[0] + self.s * u[1])
        ) / self.length
        uniaxial_set_trial_strain(self.materials[3], self.states[3], self.deformation[3])
        var normal = self.states[3].sig_t
        for i in range(3):
            uniaxial_set_trial_strain_rate(
                self.materials[i], self.states[i], self.deformation[i], normal, 0.0
            )
        self.displacement = u.copy()

    def commit(mut self):
        self.shear_energy += joint_uniaxial_commit_energy(self.materials[2], self.states[2])
        for i in range(4):
            uniaxial_commit(self.states[i])
        self.committed_deformation = self.deformation
        self.committed_displacement = self.displacement.copy()

    def revert_trial(mut self):
        for i in range(4):
            uniaxial_revert_trial(self.states[i])
        self.deformation = self.committed_deformation
        self.displacement = self.committed_displacement.copy()

    def write_tangent(self, initial: Bool, mut stiffness: List[Float64]):
        var k = self.flexural_tangent(initial)
        var axial_tangent = (
            uni_mat_initial_tangent(self.materials[3]) if initial else self.states[3].tangent_t
        ) / self.length
        var x = 1.0 / self.length
        var axial = [-self.c, -self.s, 0.0, self.c, self.s, 0.0]
        var i_rot = [-self.s * x, self.c * x, 1.0, self.s * x, -self.c * x, 0.0]
        var j_rot = [-self.s * x, self.c * x, 0.0, self.s * x, -self.c * x, 1.0]
        for i in range(6):
            for j in range(6):
                stiffness[i * 6 + j] = (
                    axial_tangent * axial[i] * axial[j]
                    + i_rot[i] * (k[0] * i_rot[j] + k[1] * j_rot[j])
                    + j_rot[i] * (k[2] * i_rot[j] + k[3] * j_rot[j])
                )

    def global_force(self) -> List[Float64]:
        var n = self.states[3].sig_t
        var v = self.states[2].sig_t
        var x = -n * self.c - v * self.s
        var y = -n * self.s + v * self.c
        return [x, y, self.states[0].sig_t, -x, -y, self.states[1].sig_t]

    def record(self, response: String) -> List[Float64]:
        if response == "localForce":
            return [
                -self.states[3].sig_t,
                self.states[2].sig_t,
                self.states[0].sig_t,
                self.states[3].sig_t,
                -self.states[2].sig_t,
                self.states[1].sig_t,
            ]
        if response == "force":
            return self.global_force()
        if response == "basicStiffness":
            var stiffness = List[Float64](length=36, fill=0.0)
            for i in range(4):
                stiffness[7 * i] = self.states[i].tangent_t
            return stiffness^
        if response.startswith("material "):
            var quantity = String(response[byte=9:])
            return joint_uniaxial_response(
                self.materials[2],
                self.states[2],
                quantity,
                self.shear_energy,
            )
        var result: List[Float64] = []
        if response == "deformation" or response == "defoANDforce":
            for i in range(4):
                result.append(self.states[i].eps_t)
            if response == "defoANDforce":
                for i in range(4):
                    result.append(self.states[i].sig_t)
        return result^


def beam_gt_response_name(response: String) -> String:
    if response == "basicStiffness":
        return response
    if response in ["force", "forces", "globalForces", "globalforces"]:
        return "force"
    if response in ["localForce", "localForces", "basicForce", "basicForces"]:
        return "localForce"
    if response in ["defo", "deformations", "deformation", "basicDeformation"]:
        return "deformation"
    if response in ["defoANDforce", "deformationANDforces", "deformationsANDforces"]:
        return "defoANDforce"
    return ""
