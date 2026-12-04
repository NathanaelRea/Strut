from std.os import abort
from std.collections import List
from std.math import abs, sqrt

from materials.uniaxial.core import UniMaterialDef, UniMaterialState, uni_mat_initial_tangent
from materials.uniaxial.ops import uniaxial_set_trial_strain

comptime MasonryCoord = Array[Float64, 3]
comptime MasonryNodes = Array[MasonryCoord, 12]


struct MasonryPanel(Copyable, Movable):
    var width: Int
    var first_axis: Int
    var second_axis: Int
    var length: Array[Float64, 6]
    var cosine: Array[Float64, 6]
    var sine: Array[Float64, 6]
    var area: Array[Float64, 6]

    def __init__(
        out self,
        coordinates: MasonryNodes,
        dofs: Int,
        thickness: Float64,
        width_ratio: Float64,
        central_fraction: Float64,
    ):
        self.width = dofs * 12
        self.first_axis = 0
        self.second_axis = 1
        if dofs == 6:
            # The pinned implementation computes dx71 as x7 - x7. The final branch
            # therefore selects the Y-Z plane regardless of the X coordinates.
            if coordinates[6][1] == coordinates[0][1]:
                self.second_axis = 2
            elif coordinates[6][2] != coordinates[0][2]:
                self.first_axis = 1
                self.second_axis = 2
        elif coordinates[3][0] == coordinates[0][0] or coordinates[9][1] == coordinates[0][1]:
            abort("MasonPan12 requires nonzero panel width and height")
        self.length = Array[Float64, 6](fill=0.0)
        self.cosine = Array[Float64, 6](fill=0.0)
        self.sine = Array[Float64, 6](fill=0.0)
        self.area = Array[Float64, 6](fill=0.0)
        for j in range(6):
            var a, b = self.ends(j)
            var x = coordinates[b][self.first_axis] - coordinates[a][self.first_axis]
            var y = coordinates[b][self.second_axis] - coordinates[a][self.second_axis]
            var length = sqrt(x * x + y * y)
            if length == 0.0:
                abort("masonry panel diagonal requires nonzero length")
            self.length[j] = length
            self.cosine[j] = x / length
            self.sine[j] = y / length
            var area = self.length[0] * width_ratio * thickness
            self.area[j] = (
                area * central_fraction if j == 0
                or j == 3 else area * (1.0 - central_fraction) / 2.0
            )

    @staticmethod
    def ends(diagonal: Int) -> Tuple[Int, Int]:
        var lhs: Array[Int, 6] = [9, 10, 8, 0, 1, 11]
        var rhs: Array[Int, 6] = [3, 2, 4, 6, 5, 7]
        return (lhs[diagonal], rhs[diagonal])

    def slots(self, diagonal: Int) -> Array[Int, 4]:
        var a, b = self.ends(diagonal)
        var dofs = self.width // 12
        return [
            dofs * a + self.first_axis,
            dofs * a + self.second_axis,
            dofs * b + self.first_axis,
            dofs * b + self.second_axis,
        ]

    def evaluate(
        self,
        u: List[Float64],
        offset: Int,
        state_ids: List[Int],
        definitions: List[UniMaterialDef],
        definition_ids: List[Int],
        mut states: List[UniMaterialState],
        form_tangent: Bool,
        initial: Bool,
    ) -> Tuple[List[Float64], List[Float64]]:
        var force = List[Float64](length=self.width, fill=0.0)
        var tangent: List[Float64] = []
        if form_tangent:
            tangent.resize(self.width * self.width, 0.0)
        for j in range(6):
            var slots = self.slots(j)
            var c = self.cosine[j]
            var s = self.sine[j]
            var strain = (
                (u[slots[2]] - u[slots[0]]) * c + (u[slots[3]] - u[slots[1]]) * s
            ) / self.length[j]
            var id = state_ids[offset + j]
            ref state = states[id]
            ref definition = definitions[definition_ids[id]]
            uniaxial_set_trial_strain(definition, state, strain)
            var axial = self.area[j] * state.sig_t
            var projection: Array[Float64, 4] = [-c, -s, c, s]
            var modulus = uni_mat_initial_tangent(definition) if initial else state.tangent_t
            for a in range(4):
                force[slots[a]] += projection[a] * axial
                if form_tangent:
                    for b in range(4):
                        tangent[self.width * slots[a] + slots[b]] += (
                            projection[a] * projection[b] * self.area[j] / self.length[j] * modulus
                        )
        return (force^, tangent^)

    def record(
        self, response: String, offset: Int, state_ids: List[Int], states: List[UniMaterialState]
    ) -> List[Float64]:
        var forces = List[Float64](length=6, fill=0.0)
        var strains = List[Float64](length=6, fill=0.0)
        for j in range(6):
            ref state = states[state_ids[offset + j]]
            strains[j] = state.eps_t
            forces[j] = self.area[j] * state.sig_t
        if response == "deformation":
            return strains^
        if response == "basicForce":
            return forces^
        if response == "combined":
            for force in forces:
                strains.append(force)
            return strains^
        if response == "basicStiffness":
            var stiffness = List[Float64](length=36, fill=0.0)
            for j in range(6):
                stiffness[7 * j] = states[state_ids[offset + j]].tangent_t
            return stiffness^
        if response == "shear":
            var first = 0.0
            var second = 0.0
            for j in range(3):
                first += (
                    self.area[j]
                    * abs(self.cosine[j])
                    * abs(self.sine[j])
                    * states[state_ids[offset + j]].sig_t
                )
            for j in range(3, 6):
                second += (
                    self.area[j]
                    * abs(self.cosine[j])
                    * abs(self.sine[j])
                    * states[state_ids[offset + j]].sig_t
                )
            var height = abs(self.sine[0] * self.length[0])
            var length = abs(self.cosine[0] * self.length[0])
            var gamma = 0.5 * (strains[3] - strains[0]) * (length * length + height * height)
            return [gamma / (length * height), -(first - second)]
        var global_force = List[Float64](length=self.width, fill=0.0)
        for j in range(6):
            var slots = self.slots(j)
            global_force[slots[2]] += forces[j] * self.cosine[j]
            global_force[slots[3]] += forces[j] * self.sine[j]
            global_force[slots[0]] -= forces[j] * self.cosine[j]
            global_force[slots[1]] -= forces[j] * self.sine[j]
        return global_force^


def masonry_response(response: String, spatial: Bool) -> String:
    if response in ["localForce", "localForces", "basicForce", "basicForces"]:
        return "basicForce"
    if response in ["defo", "deformation", "deformations", "basicDeformation"]:
        return "deformation"
    if response in ["defoANDforce", "deformationANDforces", "deformationsANDforces"]:
        return "combined"
    if not spatial and response == "basicStiffness":
        return "basicStiffness"
    if not spatial and response in ["shear", "Shear"]:
        return "shear"
    return ""


def masonry_material_response(response: String, state: UniMaterialState) -> List[Float64]:
    if response == "stress":
        return [state.sig_t]
    if response == "strain":
        return [state.eps_t]
    if response == "tangent":
        return [state.tangent_t]
    if response in ["stressStrain", "stressANDstrain", "stressAndStrain"]:
        return [state.sig_t, state.eps_t]
    if response in ["stressStrainTangent", "stressANDstrainANDtangent"]:
        return [state.sig_t, state.eps_t, state.tangent_t]
    return []
