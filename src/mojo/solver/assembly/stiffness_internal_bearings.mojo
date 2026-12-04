from elements.tfp_state import TFPEnds
from elements.tfp_kernel import tfp_forces, tfp_tangent, update_tfp
from elements.fp_bearing_ptv import fp_ptv_shear
from std.collections import List
from std.math import sqrt
from elements.bearing_state import BEARING_EPSILON, BearingHistory, BearingMatrix, BearingVector
from elements.elastomeric_bearing_bouc_wen import (
    update_elastomeric_bouc_wen,
    update_modified_bouc_wen,
)
from elements.elastomeric_bearing_plasticity import update_elastomeric_plasticity
from elements.flat_slider_bearing import update_flat_slider
from elements.link import link_orientation_matrix
from elements.rubber_bearing import update_rubber_bearing
from elements.single_fp_bearing import single_fp_axial_displacement, update_single_fp
from elements.triple_friction_pendulum import update_triple_pendulum_shear
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_set_trial_strain_rate,
)
from solver.assembly.stiffness_internal_shared import _elem_dof
from solver.run_case.input_types import ElementInput, ElementTypeTag, NodeInput

comptime BearingFlatMatrix = Array[Float64, 144]


struct BearingGeometry(Movable):
    var ndf: Int
    var sliding_at_node_j: Bool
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
        self.sliding_at_node_j = elem.type == "RJWatsonEqsBearing"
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
        if self.sliding_at_node_j:
            swap(first, second)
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
            var torsion = 9 if self.sliding_at_node_j else 3
            var other_torsion = 12 - torsion
            var arm = self.length_i if self.sliding_at_node_j else self.length_j
            var rotation = 4 if self.sliding_at_node_j else 10
            kl[torsion][1] = force[2]
            kl[torsion][2] = -force[1]
            kl[torsion][7] = -force[2]
            kl[torsion][8] = force[1]
            kl[torsion][rotation] = force[1] * arm
            kl[torsion][rotation + 1] = force[2] * arm
            kl[other_torsion][rotation] = -kl[torsion][rotation]
            kl[other_torsion][rotation + 1] = -kl[torsion][rotation + 1]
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
            if not self.sliding_at_node_j:
                force[rotation] += moment
            if not sliding or self.sliding_at_node_j:
                force[other] += moment
                var offset_i = axial * self.length_i * local[rotation]
                force[rotation] += offset_i
                force[other] -= offset_i
            if not self.sliding_at_node_j:
                var offset_j = axial * self.length_j * local[other]
                force[rotation] -= offset_j
                force[other] += offset_j
        if sliding and self.ndf == 6:
            var axis = 9 if self.sliding_at_node_j else 3
            var other_axis = 12 - axis
            var arm = self.length_i if self.sliding_at_node_j else self.length_j
            var rotation = 4 if self.sliding_at_node_j else 10
            force[axis] += basic[1] * (local[8] - local[2]) - basic[2] * (local[7] - local[1])
            var torsion = arm * (basic[1] * local[rotation] + basic[2] * local[rotation + 1])
            force[axis] += torsion
            force[other_axis] -= torsion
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


def _update_rj_watson_springs(
    shear_count: Int,
    velocity: BearingVector,
    dt: Float64,
    state_ids: List[Int],
    offset: Int,
    definitions: List[UniMaterialDef],
    definition_ids: List[Int],
    mut states: List[UniMaterialState],
):
    var axial = state_ids[offset]
    for i in range(shear_count):
        var axis = i + 1
        var state_id = state_ids[offset + axis]
        var strain = states[axial].bearing_history[0].displacement[axis]
        uniaxial_set_trial_strain_rate(
            definitions[definition_ids[state_id]], states[state_id], strain, velocity[axis], dt
        )
        ref history = states[axial].bearing_history[0]
        history.force[axis] += states[state_id].sig_t
        history.shear_tangent[i][i] += states[state_id].tangent_t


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
) -> Bool:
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
        if shear_count == 2 or geometry.sliding_at_node_j:
            # These elements reset plastic displacement at zero axial
            # force and test for tension after zeroing the basic forces.
            history.internal = [history.displacement[1], history.displacement[2]]
        elif compression > 0.0:
            history.internal[0] = history.displacement[1]
            history.uplift_scale = (
                BEARING_EPSILON if elem.type == "flatSliderBearing" else elem.bearing.uplift_factor
            )
            uniaxial_set_trial_strain_rate(axial_def, states[axial_id], previous_strain, 0.0, dt)
        if geometry.sliding_at_node_j:
            _update_rj_watson_springs(
                shear_count, velocity, dt, state_ids, offset, definitions, definition_ids, states
            )
        return True

    if geometry.sliding_at_node_j:
        for axis in range(1, shear_count + 1):
            var spring_force = states[state_ids[offset + axis]].sig_t
            states[axial_id].bearing_history[0].force[axis] -= spring_force
    ref history = states[axial_id].bearing_history[0]
    history.contact = True
    history.uplift_scale = 1.0
    history.force[0] = compression
    var converged = True
    if elem.type == "flatSliderBearing" or geometry.sliding_at_node_j:
        converged = update_flat_slider(
            elem.bearing,
            elem.friction,
            shear_count,
            velocity,
            local,
            history,
            geometry.sliding_at_node_j,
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
        return False
    if geometry.sliding_at_node_j:
        _update_rj_watson_springs(
            shear_count, velocity, dt, state_ids, offset, definitions, definition_ids, states
        )
    for axis in range(shear_count + 1, geometry.ndf):
        var m = axis if geometry.sliding_at_node_j else axis - shear_count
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
    return True


def _pendulum_relative_values(elem: ElementInput, values: List[Float64]) -> BearingVector:
    # The element is aligned with global Z, X, Y, regardless of nodal offsets.
    var global_axes = [2, 0, 1, 5, 3, 4]
    var relative = BearingVector(fill=0)
    if len(values) != 0:
        for i in range(6):
            var axis = global_axes[i]
            relative[i] = values[_elem_dof(elem, axis + 6)] - values[_elem_dof(elem, axis)]
    return relative^


def _triple_pendulum_update(
    elem: ElementInput,
    nodes: List[NodeInput],
    displacement: BearingVector,
    velocity: BearingVector,
    dt: Float64,
    time: Float64,
    state_ids: List[Int],
    offset: Int,
    definitions: List[UniMaterialDef],
    definition_ids: List[Int],
    mut states: List[UniMaterialState],
):
    var axial_id = state_ids[offset]
    ref axial_def = definitions[definition_ids[axial_id]]
    var previous_strain = states[axial_id].eps_t
    uniaxial_set_trial_strain_rate(axial_def, states[axial_id], displacement[0], velocity[0], dt)
    var vertical = states[axial_id].sig_t
    var axial_tangent = states[axial_id].tangent_t
    if vertical >= 0.0:
        axial_tangent = uni_mat_initial_tangent(axial_def)
        if vertical > axial_tangent * BEARING_EPSILON:
            uniaxial_set_trial_strain_rate(axial_def, states[axial_id], previous_strain, 0.0, dt)
            axial_tangent = elem.triple_pendulum.tension_stiffness
        vertical = -elem.triple_pendulum.minimum_vertical_force

    for axis in range(3, 6):
        var id = state_ids[offset + axis - 2]
        uniaxial_set_trial_strain_rate(
            definitions[definition_ids[id]], states[id], displacement[axis], velocity[axis], dt
        )

    ref bearing = states[axial_id].bearing_history[0]
    ref history = bearing.triple[0]
    history.normal = -vertical
    history.vertical_tangent = axial_tangent
    update_triple_pendulum_shear(
        elem.triple_pendulum,
        elem.pendulum_friction,
        [displacement[1], displacement[2]],
        [bearing.committed_displacement[1], bearing.committed_displacement[2]],
        dt,
        history,
        time,
    )
    bearing.displacement = BearingVector(fill=0)
    for axis in range(3):
        bearing.displacement[axis] = displacement[axis]
    var dx = displacement[1]
    var dy = displacement[2]
    var fx = -vertical * history.trial.force[0]
    var fy = -vertical * history.trial.force[1]
    var height = nodes[elem.node_index_2].z - nodes[elem.node_index_1].z
    bearing.force[0] = vertical
    bearing.force[1] = fx
    bearing.force[2] = fy
    bearing.force[3] = states[state_ids[offset + 1]].sig_t + (fx * dy - fy * dx) / 2.0
    bearing.force[4] = states[state_ids[offset + 2]].sig_t + (-vertical * dy + fy * height) / 2.0
    bearing.force[5] = states[state_ids[offset + 3]].sig_t + (vertical * dx - fx * height) / 2.0


def _triple_pendulum_force(basic: BearingVector, record_local: Bool) -> BearingVector:
    var global_axes = [2, 0, 1, 5, 3, 4]
    var force = BearingVector(fill=0)
    for axis in range(6):
        var index = axis if record_local else global_axes[axis]
        force[index] = -basic[axis] if axis < 3 else basic[axis]
        force[index + 6] = basic[axis]
    return force^


def _triple_pendulum_tangent(
    elem: ElementInput,
    state_ids: List[Int],
    offset: Int,
    definitions: List[UniMaterialDef],
    definition_ids: List[Int],
    states: List[UniMaterialState],
    initial_tangent: Bool,
) -> BearingFlatMatrix:
    ref history = states[state_ids[offset]].bearing_history[0].triple[0]
    var axes = [2, 5, 3, 4]
    var matrix = BearingFlatMatrix(fill=0)
    for i in range(4):
        var id = state_ids[offset + i]
        var stiffness = states[id].tangent_t
        if initial_tangent:
            stiffness = uni_mat_initial_tangent(definitions[definition_ids[id]])
        elif i == 0:
            stiffness = history.vertical_tangent
        var axis = axes[i]
        matrix[axis * 12 + axis] = stiffness
        matrix[(axis + 6) * 12 + axis + 6] = stiffness
        matrix[axis * 12 + axis + 6] = -stiffness
        matrix[(axis + 6) * 12 + axis] = -stiffness
    for i in range(2):
        for j in range(2):
            var stiffness = history.normal * history.trial.tangent[i][j]
            if initial_tangent:
                stiffness = history.elastic / 3.0 * elem.triple_pendulum.weight if i == j else 0.0
            matrix[i * 12 + j] = stiffness
            matrix[(i + 6) * 12 + j + 6] = stiffness
            matrix[i * 12 + j + 6] = -stiffness
            matrix[(i + 6) * 12 + j] = -stiffness
    return matrix^


def _rubber_bearing_response(
    geometry: BearingGeometry,
    local: BearingVector,
    velocity: BearingVector,
    time: Float64,
    mut history: BearingHistory,
    form_tangent: Bool,
    initial_tangent: Bool,
    update: Bool,
) -> Tuple[BearingVector, BearingFlatMatrix]:
    ref rubber = history.rubber[0]
    if update:
        history.displacement = geometry.basic_values(local)
        history.local_update_failed = not update_rubber_bearing(
            rubber,
            history.displacement,
            history.committed_displacement,
            velocity,
            time,
            history.committed_internal,
            history.internal,
            history.force,
            history.shear_tangent,
        )
    var force = geometry.global_force(geometry.local_force(history.force, local, False))
    if not form_tangent:
        return (force^, BearingFlatMatrix(fill=0))

    var basic = BearingMatrix(fill=BearingVector(fill=0))
    for i in range(6):
        basic[i][i] = rubber.initial_tangent[i]
    var geometric = BearingMatrix(fill=BearingVector(fill=0))
    if not initial_tangent:
        basic[0][0] = rubber.axial_tangent
        for i in range(2):
            for j in range(2):
                basic[i + 1][j + 1] = history.shear_tangent[i][j]
        geometric = geometry.geometric_matrix(history.force, False)
    return (force^, geometry.global_tangent(basic, geometric))


def _multi_fp_force(basic: BearingVector, ndf: Int) -> BearingVector:
    var force = BearingVector(fill=0)
    for i in range(2):
        force[i] = -basic[i]
        force[i + ndf] = basic[i]
    return force^


def _multi_fp_response(
    elem: ElementInput,
    ndf: Int,
    u: List[Float64],
    state_ids: List[Int],
    offset: Int,
    definitions: List[UniMaterialDef],
    definition_ids: List[Int],
    mut states: List[UniMaterialState],
    form_tangent: Bool,
    initial_tangent: Bool,
    update: Bool,
) -> Tuple[BearingVector, BearingFlatMatrix]:
    var lateral = state_ids[offset]
    var vertical = state_ids[offset + 1]
    ref vertical_def = definitions[definition_ids[vertical]]
    var external_material = elem.material_count != 0
    if update:
        var ux = 0.0
        var uy = 0.0
        if len(u) > 0:
            ux = u[_elem_dof(elem, ndf)] - u[_elem_dof(elem, 0)]
            uy = u[_elem_dof(elem, ndf + 1)] - u[_elem_dof(elem, 1)]
        if external_material:
            uniaxial_set_trial_strain_rate(
                definitions[definition_ids[lateral]], states[lateral], ux, 0.0, 0.0
            )
        uniaxial_set_trial_strain_rate(vertical_def, states[vertical], uy, 0.0, 0.0)
        var shear = states[lateral].sig_t
        var axial = states[vertical].sig_t
        ref history = states[lateral].bearing_history[0]
        ref multi_fp = history.multi_fp[0]
        if not external_material:
            multi_fp.set_trial(ux)
            shear = multi_fp.trial_stress
        history.displacement[0] = ux
        history.displacement[1] = uy
        history.force[0] = shear * multi_fp.committed_weight
        history.force[1] = axial
    ref history = states[lateral].bearing_history[0]
    var tangent = BearingFlatMatrix(fill=0)
    if form_tangent:
        ref multi_fp = history.multi_fp[0]
        var lateral_stiffness: Float64
        if external_material:
            lateral_stiffness = uni_mat_initial_tangent(
                definitions[definition_ids[lateral]]
            ) if initial_tangent else states[lateral].tangent_t
        else:
            lateral_stiffness = multi_fp.stiffness(initial_tangent)
        var weight = multi_fp.initial_weight if initial_tangent else multi_fp.committed_weight
        var vertical_stiffness = uni_mat_initial_tangent(
            vertical_def
        ) if initial_tangent else states[vertical].tangent_t
        var basic = [weight * lateral_stiffness, vertical_stiffness]
        var width = 2 * ndf
        for i in range(2):
            var j = i + ndf
            tangent[i * width + i] = basic[i]
            tangent[j * width + j] = basic[i]
            tangent[i * width + j] = -basic[i]
            tangent[j * width + i] = -basic[i]
    return (_multi_fp_force(history.force, ndf), tangent^)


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
    time: Float64,
) -> Tuple[BearingVector, BearingFlatMatrix]:
    if elem.type == "MultiFP2d":
        return _multi_fp_response(
            elem,
            ndf,
            u,
            state_ids,
            offset,
            definitions,
            definition_ids,
            states,
            form_tangent,
            initial_tangent,
            update,
        )
    if elem.tfp:
        ref history = states[state_ids[offset]].bearing_history[0].tfp[0]
        var planar = ndf == 3
        if update or initial_tangent:
            var horizontal: TFPEnds = [
                u[elem.dof_1],
                0.0 if planar else u[elem.dof_2],
                u[elem.dof_4] if planar else u[elem.dof_7],
                0.0 if planar else u[elem.dof_8],
            ]
            var axial = u[elem.dof_2] - u[elem.dof_5] if planar else u[elem.dof_3] - u[elem.dof_9]
            update_tfp(elem.tfp.value(), horizontal, axial, planar, history)
        var force = tfp_forces(history, ndf)
        var tangent = tfp_tangent(history, ndf) if form_tangent else BearingFlatMatrix(fill=0.0)
        return (force^, tangent^)
    if elem.type in ["TripleFrictionPendulum", "TripleFrictionPendulumX"]:
        if update:
            _triple_pendulum_update(
                elem,
                nodes,
                _pendulum_relative_values(elem, u),
                _pendulum_relative_values(elem, v),
                dt,
                time,
                state_ids,
                offset,
                definitions,
                definition_ids,
                states,
            )
        var force = _triple_pendulum_force(
            states[state_ids[offset]].bearing_history[0].force, False
        )
        var tangent = BearingFlatMatrix(fill=0)
        if form_tangent:
            tangent = _triple_pendulum_tangent(
                elem, state_ids, offset, definitions, definition_ids, states, initial_tangent
            )
        return (force^, tangent^)
    var geometry = BearingGeometry(elem, nodes, ndf)
    var local = geometry.local_values(elem, u)
    if elem.fp_ptv and update:
        var axial = state_ids[offset]
        var basic_u = geometry.basic_values(local)
        var local_v = geometry.local_values(elem, v)
        var basic_v = geometry.basic_values(local_v)
        uniaxial_set_trial_strain_rate(
            definitions[definition_ids[axial]],
            states[axial],
            basic_u[0],
            basic_v[0],
            dt,
        )
        var normal = states[axial].sig_t
        var uplift = normal >= 0.0
        ref history = states[axial].bearing_history[0]
        history.displacement = basic_u.copy()
        history.force[0] = -0.0001 * normal if uplift else normal
        history.local_update_failed = False
        if history.force[0] < 0.0:
            var static_motion = True
            for i in range(3):
                static_motion = static_motion and local_v[i] == 0.0 and local_v[i + 6] == 0.0
            if static_motion:
                basic_u[5] = 0.0
                basic_v[5] = 0.0
                history.displacement[5] = 0.0
            var old_y = history.force[1]
            var old_z = history.force[2]
            fp_ptv_shear(elem.bearing, elem.fp_ptv.value(), local, basic_v, time, uplift, history)
            var dy = history.force[1] - old_y
            var dz = history.force[2] - old_z
            var iterations = 2 if sqrt(dy * dy + dz * dz) >= elem.bearing.tolerance else 1
            history.local_update_failed = iterations >= elem.bearing.iterations
            for i in range(3, 6):
                var state_id = state_ids[offset + i - 2]
                uniaxial_set_trial_strain_rate(
                    definitions[definition_ids[state_id]],
                    states[state_id],
                    basic_u[i],
                    basic_v[i],
                    dt,
                )
                states[axial].bearing_history[0].force[i] = states[state_id].sig_t
    if elem.bouc_wen_mod:
        ref parameters = elem.bouc_wen_mod.value()
        ref history = states[state_ids[offset]].bearing_history[0]
        var k = parameters.stiffness
        if update:
            history.displacement = geometry.basic_values(local)
            history.force[0] = k[0] * history.displacement[0]
            var converged = update_modified_bouc_wen(
                elem.bearing,
                history.force[0] / k[3],
                parameters.pressure_scale,
                parameters.pressure_constant,
                parameters.temperature_scale,
                history,
            )
            history.local_update_failed = not converged
            history.force[3] = k[1] * history.displacement[3]
            history.force[4] = k[2] * history.displacement[4]
            history.force[5] = k[2] * history.displacement[5]
        var force = geometry.global_force(geometry.local_force(history.force, local, False))
        var tangent = BearingFlatMatrix(fill=0)
        if form_tangent:
            var basic = BearingMatrix(fill=BearingVector(fill=0))
            basic[0][0] = k[0]
            basic[3][3] = k[1]
            basic[4][4] = k[2]
            basic[5][5] = k[2]
            if initial_tangent:
                basic[1][1] = elem.bearing.stiffness
                basic[2][2] = elem.bearing.stiffness
            else:
                for i in range(2):
                    for j in range(2):
                        basic[i + 1][j + 1] = history.shear_tangent[i][j]
            var geometric = BearingMatrix(fill=BearingVector(fill=0))
            if not initial_tangent:
                geometric = geometry.geometric_matrix(history.force, False)
            tangent = geometry.global_tangent(basic, geometric)
        return (force^, tangent^)
    if elem.yamamoto_hdr:
        ref law = elem.yamamoto_hdr.value()
        ref history = states[state_ids[offset]].bearing_history[0]
        if update:
            history.displacement = geometry.basic_values(local)
            var result = law.evaluate(
                [history.displacement[1], history.displacement[2]],
                [history.committed_displacement[1], history.committed_displacement[2]],
                history.committed_internal,
            )
            history.internal = result[0].copy()
            history.force[1] = result[1][0]
            history.force[2] = result[1][1]
        var force = geometry.global_force(geometry.local_force(history.force, local, False))
        var tangent = BearingFlatMatrix(fill=0)
        if form_tangent:
            # The reference supplies the initial diagonal shear tangent throughout loading.
            var basic = BearingMatrix(fill=BearingVector(fill=0))
            basic[1][1] = law.initial_tangent()
            basic[2][2] = basic[1][1]
            var local_tangent = BearingMatrix(fill=BearingVector(fill=0))
            tangent = geometry.global_tangent(basic, local_tangent)
        return (force^, tangent^)
    if len(elem.rubber_bearing) != 0:
        return _rubber_bearing_response(
            geometry,
            local,
            geometry.basic_values(geometry.local_values(elem, v)),
            time,
            states[state_ids[offset]].bearing_history[0],
            form_tangent,
            initial_tangent,
            update,
        )
    if update and not elem.fp_ptv:
        var velocity = geometry.basic_values(geometry.local_values(elem, v))
        var converged = _bearing_update(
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
        states[state_ids[offset]].bearing_history[0].local_update_failed = not converged
    ref history = states[state_ids[offset]].bearing_history[0]
    var sliding = elem.friction.kind != 0 or Bool(elem.fp_ptv)
    var force = geometry.global_force(geometry.local_force(history.force, local, sliding))
    if not form_tangent:
        return (force^, BearingFlatMatrix(fill=0))

    var shear_count = 1 if ndf == 3 else 2
    var basic = BearingMatrix(fill=BearingVector(fill=0))
    for i in range(shear_count):
        if initial_tangent or not history.contact:
            var scale = 1.0 if initial_tangent else history.uplift_scale
            basic[i + 1][i + 1] = scale * elem.bearing.stiffness
            if geometry.sliding_at_node_j:
                var state_id = state_ids[offset + i + 1]
                basic[i + 1][i + 1] += uni_mat_initial_tangent(
                    definitions[definition_ids[state_id]]
                )
        else:
            for j in range(shear_count):
                basic[i + 1][j + 1] = history.shear_tangent[i][j]
    for axis in range(ndf):
        if axis > 0 and axis <= shear_count:
            continue
        var m = axis
        if axis > 0 and not geometry.sliding_at_node_j:
            m -= shear_count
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
    if elem.tfp:
        return bearing_vector_to_list(tfp_forces(history.tfp[0], ndf), 2 * ndf)
    if elem.type == "MultiFP2d":
        return bearing_vector_to_list(_multi_fp_force(history.force, ndf), 2 * ndf)
    if elem.type in ["TripleFrictionPendulum", "TripleFrictionPendulumX"]:
        return bearing_vector_to_list(_triple_pendulum_force(history.force, record_local), 12)
    var geometry = BearingGeometry(elem, nodes, ndf)
    var local = geometry.local_values(elem, u)
    var force = geometry.local_force(
        history.force, local, elem.friction.kind != 0 or Bool(elem.fp_ptv)
    )
    if not record_local:
        force = geometry.global_force(force)
    return bearing_vector_to_list(force, 2 * ndf)


def bearing_vector_to_list(values: BearingVector, count: Int) -> List[Float64]:
    var result = List[Float64](capacity=count)
    for i in range(count):
        result.append(values[i])
    return result^


def bearing_history_state_ids(
    elements: List[ElementInput],
    link_indices: List[Int],
    state_offsets: List[Int],
    state_ids: List[Int],
) -> List[Int]:
    var ids: List[Int] = []
    for e in link_indices:
        if elements[e].type_tag == ElementTypeTag.Bearing:
            ids.append(state_ids[state_offsets[e]])
    return ids^


def bearing_update_failed(bearing_ids: List[Int], states: List[UniMaterialState]) -> Bool:
    for state_id in bearing_ids:
        if states[state_id].bearing_history[0].local_update_failed:
            return True
    return False
