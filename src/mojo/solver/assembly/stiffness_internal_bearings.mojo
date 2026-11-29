from std.collections import List
from std.math import sqrt
from std.os import abort
from elements.bearing_state import BEARING_EPSILON, BearingHistory, BearingMatrix, BearingVector
from elements.elastomeric_bearing_bouc_wen import update_elastomeric_bouc_wen
from elements.elastomeric_bearing_plasticity import update_elastomeric_plasticity
from elements.flat_slider_bearing import update_flat_slider
from elements.link import link_orientation_matrix
from elements.single_fp_bearing import single_fp_axial_displacement, update_single_fp
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_set_trial_strain_rate,
)
from solver.assembly.stiffness_internal_shared import _elem_dof
from solver.run_case.input_types import ElementInput, NodeInput

comptime BearingFlatMatrix = Array[Float64, 144]


struct BearingGeometry(Movable):
    var ndf: Int
    var tgl: BearingMatrix
    var tlb: BearingMatrix
    var length_i: Float64
    var length_j: Float64

    def __init__(out self, elem: ElementInput, nodes: List[NodeInput], ndf: Int):
        ref first = nodes[elem.node_index_1]
        ref last = nodes[elem.node_index_2]
        var ndm = 2 if ndf == 3 else 3
        var dx = last.x - first.x
        var dy = last.y - first.y
        var dz = last.z - first.z
        var length = sqrt(dx * dx + dy * dy + dz * dz)
        var axes = link_orientation_matrix(
            ndm,
            first.x,
            first.y,
            first.z,
            last.x,
            last.y,
            last.z,
            elem.has_orient_x,
            elem.orient_x_1,
            elem.orient_x_2,
            elem.orient_x_3,
            elem.has_orient_y,
            elem.orient_y_1,
            elem.orient_y_2,
            elem.orient_y_3,
            True,
        )
        self.ndf = ndf
        self.length_i = elem.shear_dist_1 * length
        self.length_j = (1.0 - elem.shear_dist_1) * length
        self.tgl = BearingMatrix(fill=BearingVector(fill=0))
        self.tlb = BearingMatrix(fill=BearingVector(fill=0))
        for node in range(2):
            var offset = node * ndf
            for i in range(ndm):
                for j in range(ndm):
                    self.tgl[offset + i][offset + j] = axes[i][j]
                    if ndm == 3:
                        self.tgl[offset + 3 + i][offset + 3 + j] = axes[i][j]
            if ndm == 2:
                self.tgl[offset + 2][offset + 2] = axes[2][2]
        for i in range(ndf):
            self.tlb[i][i] = -1.0
            self.tlb[i][i + ndf] = 1.0
        self.tlb[1][ndf - 1] = -self.length_i
        self.tlb[1][2 * ndf - 1] = -self.length_j
        if ndm == 3:
            self.tlb[2][4] = self.length_i
            self.tlb[2][10] = self.length_j

    def local_values(self, elem: ElementInput, global_values: List[Float64]) -> BearingVector:
        var local = BearingVector(fill=0)
        if len(global_values) != 0:
            for i in range(2 * self.ndf):
                for j in range(2 * self.ndf):
                    if self.tgl[i][j] != 0.0:
                        local[i] += self.tgl[i][j] * global_values[_elem_dof(elem, j)]
        return local^

    def basic_values(self, local: BearingVector) -> BearingVector:
        var basic = BearingVector(fill=0)
        for i in range(self.ndf):
            for j in range(2 * self.ndf):
                basic[i] += self.tlb[i][j] * local[j]
        return basic^

    def geometric_matrix(self, force: BearingVector, sliding: Bool) -> BearingMatrix:
        var kl = BearingMatrix(fill=BearingVector(fill=0))
        var axial = force[0]
        var first = axial if sliding else 0.5 * axial
        var second = 0.0 if sliding else first
        var shear_count = 1 if self.ndf == 3 else 2
        for i in range(shear_count):
            var axis = 1 + i
            var rotation = self.ndf - 1 - i
            var other = rotation + self.ndf
            var sign = 1.0 if i == 0 else -1.0
            kl[rotation][axis] = -first * sign
            kl[rotation][axis + self.ndf] = first * sign
            kl[other][axis] = -second * sign
            kl[other][axis + self.ndf] = second * sign
            kl[rotation][rotation] = second * self.length_i
            kl[other][rotation] = -second * self.length_i
            kl[rotation][other] = -first * self.length_j
            kl[other][other] = first * self.length_j
        if sliding and self.ndf == 6:
            kl[3][1] = force[2]
            kl[3][2] = -force[1]
            kl[3][7] = -force[2]
            kl[3][8] = force[1]
            kl[3][10] = force[1] * self.length_j
            kl[3][11] = force[2] * self.length_j
            kl[9][10] = -kl[3][10]
            kl[9][11] = -kl[3][11]
        return kl^

    def local_force(
        self, basic: BearingVector, local: BearingVector, sliding: Bool
    ) -> BearingVector:
        var force = BearingVector(fill=0)
        for i in range(2 * self.ndf):
            for j in range(self.ndf):
                force[i] += self.tlb[j][i] * basic[j]
        var shear_count = 1 if self.ndf == 3 else 2
        var axial = basic[0] if sliding else 0.5 * basic[0]
        for i in range(shear_count):
            var axis = 1 + i
            var rotation = self.ndf - 1 - i
            var other = rotation + self.ndf
            var sign = 1.0 if i == 0 else -1.0
            var moment = axial * (local[axis + self.ndf] - local[axis]) * sign
            force[rotation] += moment
            if not sliding:
                force[other] += moment
                var offset_i = axial * self.length_i * local[rotation]
                force[rotation] += offset_i
                force[other] -= offset_i
            var offset_j = axial * self.length_j * local[other]
            force[rotation] -= offset_j
            force[other] += offset_j
        if sliding and self.ndf == 6:
            var torsion = basic[1] * (local[8] - local[2]) - basic[2] * (local[7] - local[1])
            force[3] += torsion
            torsion = self.length_j * (basic[1] * local[10] + basic[2] * local[11])
            force[3] += torsion
            force[9] -= torsion
        return force^

    def global_force(self, local: BearingVector) -> BearingVector:
        var force = BearingVector(fill=0)
        for i in range(2 * self.ndf):
            for j in range(2 * self.ndf):
                force[i] += self.tgl[j][i] * local[j]
        return force^

    def global_tangent(self, basic: BearingMatrix, mut local: BearingMatrix) -> BearingFlatMatrix:
        var count = 2 * self.ndf
        for a in range(self.ndf):
            for b in range(self.ndf):
                var tangent = basic[a][b]
                if tangent == 0.0:
                    continue
                for i in range(count):
                    var left = self.tlb[a][i]
                    if left == 0.0:
                        continue
                    for j in range(count):
                        local[i][j] += left * tangent * self.tlb[b][j]
        var right = BearingMatrix(fill=BearingVector(fill=0))
        for i in range(count):
            for j in range(count):
                for k in range(count):
                    right[i][j] += local[i][k] * self.tgl[k][j]
        var stiffness = BearingFlatMatrix(fill=0)
        for i in range(count):
            for j in range(count):
                for k in range(count):
                    stiffness[i * count + j] += self.tgl[k][i] * right[k][j]
        return stiffness^


def _bearing_update(
    elem: ElementInput,
    geometry: BearingGeometry,
    local: BearingVector,
    velocity: BearingVector,
    dt: Float64,
    state_ids: List[Int],
    offset: Int,
    definitions: List[UniMaterialDef],
    definition_ids: List[Int],
    mut states: List[UniMaterialState],
):
    var shear_count = 1 if geometry.ndf == 3 else 2
    var axial_id = state_ids[offset]
    var previous_strain = states[axial_id].eps_t
    ref axial_def = definitions[definition_ids[axial_id]]
    var displacement = geometry.basic_values(local)
    var axial_displacement = displacement[0]
    if elem.type == "singleFPBearing":
        axial_displacement = single_fp_axial_displacement(elem.bearing, displacement, shear_count)
    states[axial_id].bearing_history[0].displacement = displacement^
    uniaxial_set_trial_strain_rate(axial_def, states[axial_id], axial_displacement, velocity[0], dt)
    var sliding = elem.friction.kind != 0
    var compression = states[axial_id].sig_t
    if sliding and compression >= 0.0:
        ref history = states[axial_id].bearing_history[0]
        history.contact = False
        history.uplift_scale = 1.0
        history.shear_tangent = [[elem.bearing.stiffness, 0.0], [0.0, elem.bearing.stiffness]]
        history.force = BearingVector(fill=0.0)
        if shear_count == 2:
            # Both 3D source elements reset plastic shear displacement even
            # at zero axial force, then test the already-zeroed axial force.
            history.internal = [history.displacement[1], history.displacement[2]]
        elif compression > 0.0:
            history.internal[0] = history.displacement[1]
            history.uplift_scale = (
                BEARING_EPSILON if elem.type == "flatSliderBearing" else elem.bearing.uplift_factor
            )
            uniaxial_set_trial_strain_rate(axial_def, states[axial_id], previous_strain, 0.0, dt)
        return

    ref history = states[axial_id].bearing_history[0]
    history.contact = True
    history.uplift_scale = 1.0
    history.force[0] = compression
    var converged = True
    if elem.type == "flatSliderBearing":
        converged = update_flat_slider(
            elem.bearing, elem.friction, shear_count, velocity, local, history
        )
    elif elem.type == "singleFPBearing":
        converged = update_single_fp(
            elem.bearing, elem.friction, shear_count, velocity, local, history
        )
    elif elem.type == "elastomericBearingBoucWen":
        converged = update_elastomeric_bouc_wen(elem.bearing, shear_count, history)
    else:
        update_elastomeric_plasticity(elem.bearing, shear_count, history)
    if not converged:
        abort(elem.type + " element " + String(elem.id) + " local iteration did not converge")
    for m in range(1, geometry.ndf - shear_count):
        var axis = m + shear_count
        var state_id = state_ids[offset + m]
        var strain = states[axial_id].bearing_history[0].displacement[axis]
        uniaxial_set_trial_strain_rate(
            definitions[definition_ids[state_id]],
            states[state_id],
            strain,
            velocity[axis],
            dt,
        )
        states[axial_id].bearing_history[0].force[axis] = states[state_id].sig_t


def bearing_response(
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    u: List[Float64],
    v: List[Float64],
    dt: Float64,
    state_ids: List[Int],
    offset: Int,
    definitions: List[UniMaterialDef],
    definition_ids: List[Int],
    mut states: List[UniMaterialState],
    form_tangent: Bool,
    initial_tangent: Bool,
    update: Bool,
) -> Tuple[BearingVector, BearingFlatMatrix]:
    var geometry = BearingGeometry(elem, nodes, ndf)
    var local = geometry.local_values(elem, u)
    if update:
        var velocity = geometry.basic_values(geometry.local_values(elem, v))
        _bearing_update(
            elem,
            geometry,
            local,
            velocity,
            dt,
            state_ids,
            offset,
            definitions,
            definition_ids,
            states,
        )
    ref history = states[state_ids[offset]].bearing_history[0]
    var sliding = elem.friction.kind != 0
    var force = geometry.global_force(geometry.local_force(history.force, local, sliding))
    if not form_tangent:
        return (force^, BearingFlatMatrix(fill=0))

    var shear_count = 1 if ndf == 3 else 2
    var basic = BearingMatrix(fill=BearingVector(fill=0))
    for i in range(shear_count):
        if initial_tangent or not history.contact:
            var scale = 1.0 if initial_tangent else history.uplift_scale
            basic[i + 1][i + 1] = scale * elem.bearing.stiffness
        else:
            for j in range(shear_count):
                basic[i + 1][j + 1] = history.shear_tangent[i][j]
    for m in range(ndf - shear_count):
        var axis = 0 if m == 0 else m + shear_count
        var state_id = state_ids[offset + m]
        if initial_tangent or not history.contact:
            var scale = 1.0 if initial_tangent else history.uplift_scale
            basic[axis][axis] = scale * uni_mat_initial_tangent(
                definitions[definition_ids[state_id]]
            )
        else:
            basic[axis][axis] = states[state_id].tangent_t
    var kl = BearingMatrix(fill=BearingVector(fill=0))
    if not initial_tangent:
        kl = geometry.geometric_matrix(history.force, sliding)
    return (force^, geometry.global_tangent(basic, kl))


def bearing_force_for_recorder(
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    u: List[Float64],
    history: BearingHistory,
    record_local: Bool,
) -> List[Float64]:
    var geometry = BearingGeometry(elem, nodes, ndf)
    var local = geometry.local_values(elem, u)
    var force = geometry.local_force(history.force, local, elem.friction.kind != 0)
    if not record_local:
        force = geometry.global_force(force)
    return bearing_vector_to_list(force, 2 * ndf)


def bearing_vector_to_list(values: BearingVector, count: Int) -> List[Float64]:
    var result = List[Float64](capacity=count)
    for i in range(count):
        result.append(values[i])
    return result^
