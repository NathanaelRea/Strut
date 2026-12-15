from std.math import sqrt
from elements import link_orientation_matrix
from elements.beam2d import beam2d_global_stiffness_flat
from elements.beam3d import beam3d_global_stiffness
from elements.corot_truss import CorotTrussChord, TrussVector
from elements.elastic_timoshenko_mass import consistent_beam_mass
from materials.uniaxial.core import uni_mat_initial_tangent, uni_mat_is_elastic
from solver.assembly.context import AssemblyState
from solver.assembly.frame_mass import add_frame_recorded_excitation, lumped_beam_end_mass
from solver.assembly.stiffness_internal_links import (
    _two_node_link_tgl,
    _two_node_link_tlb,
    _zero_length_projection,
    _zero_length_relative_dofs,
    _zero_length_row,
    link_global_matrix,
)
from solver.assembly.stiffness_internal_shared import _elem_dir, _elem_damp_material
from solver.run_case.analysis_context import AnalysisModel
from solver.run_case.input_types import ElementInput, RayleighInput, UniformExcitationInput
from solver.time_series import eval_time_series_input
from tag_types import ElementTypeTag, GeomTransfTag


def dynamic_force_supported(elem: ElementInput, model: AnalysisModel) -> Bool:
    if elem.damping_tag >= 0 or elem.damp_material_count != 0:
        return False
    if elem.type in ["truss", "corotTruss"]:
        return not elem.truss_aux
    if elem.type in ["zeroLength", "twoNodeLink"]:
        return not elem.has_pdelta and len(elem.link_matrix) == 0
    if elem.type in ["elasticBeamColumn2d", "elasticBeamColumn3d"]:
        ref section = model.assembly.typed_sections_by_id[elem.section]
        return (
            elem.geom_tag == GeomTransfTag.Linear
            and not section.timoshenko
            and not section.bending_y
            and not section.bending_z
            and not (elem.type == "elasticBeamColumn3d" and elem.use_cmass)
        )
    return False


def _skip_rayleigh(elem: ElementInput, require_opt_in: Bool) -> Bool:
    return (
        require_opt_in
        and elem.type_tag
        in [ElementTypeTag.Truss, ElementTypeTag.ZeroLength, ElementTypeTag.TwoNodeLink]
        and not elem.do_rayleigh
    )


def _global_rayleigh_coefficients(damping: RayleighInput) -> SIMD[DType.float64, 4]:
    return SIMD[DType.float64, 4](
        damping.alpha_m,
        damping.beta_k,
        damping.beta_k_init,
        damping.beta_k_comm,
    )


def _rayleigh_coefficients(
    elem: ElementInput, damping: RayleighInput, require_opt_in: Bool = True
) -> SIMD[DType.float64, 4]:
    if _skip_rayleigh(elem, require_opt_in):
        return SIMD[DType.float64, 4](0.0)
    var factors = _global_rayleigh_coefficients(damping)
    for override in damping.element_beta_k_init:
        if override.tag == elem.id:
            factors[2] = override.coefficient
    for override in damping.element_factors:
        if override.tag == elem.id:
            return override.factors
    return factors


def dynamic_element_force(
    model: AnalysisModel,
    state: AssemblyState,
    element_index: Int,
    mut force: List[Float64],
    displacement: List[Float64],
    committed_velocity: List[Float64],
    velocity: List[Float64],
    acceleration: List[Float64],
    damping: RayleighInput,
    excitations: List[UniformExcitationInput],
    time: Float64,
    beam_response: String = "",
    reaction_flag: Int = 0,
    reaction_factors: Optional[SIMD[DType.float64, 4]] = None,
) raises:
    ref assembly = model.assembly
    ref elem = assembly.typed_elements[element_index]
    var width = elem.dof_count
    var half = width // 2
    var ndm = assembly.ndm
    var first = assembly.elem_dof_offsets[element_index]
    ref dofs = assembly.elem_dof_pool
    ref a = assembly.typed_nodes[elem.node_index_1]
    ref b = assembly.typed_nodes[elem.node_index_2]
    var chord = TrussVector(b.x - a.x, b.y - a.y, b.z - a.z, 0.0) + elem.truss_reference_shift
    var length = sqrt((chord * chord).reduce_add())
    var truss = elem.type_tag == ElementTypeTag.Truss
    var zero_length = elem.type_tag == ElementTypeTag.ZeroLength
    var link = elem.type_tag == ElementTypeTag.TwoNodeLink
    var frame = not (truss or zero_length or link)
    var factors = reaction_factors.value() if reaction_factors else _rayleigh_coefficients(
        elem, damping, reaction_flag != 2
    )
    var beta = factors[1] + factors[3]

    var local_mass: List[Float64] = []
    for index in range(len(state.shell_cache.frame_masses)):
        ref entry = state.shell_cache.frame_masses[index]
        if entry.element == element_index:
            local_mass = entry.matrix.copy()
            break
    if len(local_mass) == 0 and frame and elem.use_cmass and elem.rho != 0.0:
        ref section = assembly.typed_sections_by_id[elem.section]
        local_mass = consistent_beam_mass(elem, section, a, b, width, euler_bernoulli=True)
    if len(local_mass) == 0:
        local_mass.resize(width * width, 0.0)
        var lump = 0.5 * elem.element_mass if link else lumped_beam_end_mass(elem.rho, length)
        for i in range(ndm):
            local_mass[i * width + i] = lump
            local_mass[(i + half) * width + i + half] = lump

    var ground = List[Float64](length=width, fill=0.0)
    for excitation in excitations:
        var value = (
            excitation.factor
            * eval_time_series_input(
                model.time_series[excitation.accel],
                time,
                model.time_series_values,
                model.time_series_times,
            ) if time
            >= 0.0 else 0.0
        )
        if excitation.direction <= ndm:
            ground[excitation.direction - 1] += value
            ground[half + excitation.direction - 1] += value
        else:
            for j in range(half):
                ground[j] += value * excitation.rotation_component(j + 1, ndm, a.x, a.y, a.z)
                ground[half + j] += value * excitation.rotation_component(j + 1, ndm, b.x, b.y, b.z)
    var excitation_factor = 2.0 if elem.type_tag == ElementTypeTag.ElasticBeamColumn2d else 1.0
    if frame and beam_response == "" and reaction_flag == 0:
        # The recorder already includes one stored excitation contribution for some beam masses.
        var recorded = List[Float64](length=width, fill=0.0)
        add_frame_recorded_excitation(state.shell_cache.frame_masses, element_index, recorded)
        for i in range(width):
            force[i] -= recorded[i]

    var stiffness = List[Float64](length=width * width, fill=0.0)
    var material_offset = assembly.elem_uniaxial_offsets[element_index]
    if truss:
        var id = assembly.elem_uniaxial_state_ids[material_offset]
        ref material = assembly.uniaxial_defs[assembly.uniaxial_state_defs[id]]
        ref history = state.uniaxial_states[id]
        var reference = chord / length
        var direction = reference
        var geometric = 0.0
        var stress = history.sig_c
        var tangent = history.tangent_c
        if elem.type == "corotTruss":
            var relative = TrussVector(0.0)
            for i in range(ndm):
                relative[i] = displacement[dofs[first + half + i]] - displacement[dofs[first + i]]
            var current = CorotTrussChord(chord, relative)
            direction = current.direction
            geometric = stress * elem.area / current.length
        elif uni_mat_is_elastic(material) and not elem.truss_geometry_refreshed:
            # Linear Newmark can accept the nodal state without evaluating the material.
            # Recover the elastic stress on demand without altering the committed history.
            var extension = 0.0
            var rate = 0.0
            for i in range(ndm):
                var left = dofs[first + i]
                var right = dofs[first + half + i]
                extension += (
                    displacement[right] - displacement[left] - elem.truss_initial_displacement[i]
                ) * reference[i]
                rate += (committed_velocity[right] - committed_velocity[left]) * reference[i]
            tangent = material.p0
            stress = tangent * (
                extension / length - history.actuator_control_strain
            ) + material.p1 * (rate / length)
        var resisting = stress * elem.area
        if reaction_flag == 0:
            force.resize(width, 0.0)
            for i in range(ndm):
                force[i] = -resisting * direction[i]
                force[half + i] = -force[i]
        var current_tangent = beta * tangent * elem.area / length
        var initial_tangent = factors[2] * uni_mat_initial_tangent(material) * elem.area / length
        for i in range(ndm):
            for j in range(ndm):
                var projection = direction[i] * direction[j]
                var value = (
                    current_tangent * projection + initial_tangent * reference[i] * reference[j]
                )
                value += beta * geometric * ((1.0 if i == j else 0.0) - projection)
                stiffness[i * width + j] = value
                stiffness[i * width + j + half] = -value
                stiffness[(i + half) * width + j] = -value
                stiffness[(i + half) * width + j + half] = value
    elif (zero_length or link) and (beta != 0.0 or factors[2] != 0.0):
        var trans = link_orientation_matrix(
            ndm,
            a.x,
            a.y,
            a.z,
            b.x,
            b.y,
            b.z,
            elem.has_orient_x,
            elem.orient_x_1,
            elem.orient_x_2,
            elem.orient_x_3,
            elem.has_orient_y,
            elem.orient_y_1,
            elem.orient_y_2,
            elem.orient_y_3,
            link,
        )
        var count = assembly.elem_uniaxial_counts[element_index]
        var basic = List[Float64](length=count * count, fill=0.0)
        if elem.vertical_gate:
            var tolerance = elem.vertical_gate.value()[1]
            var id = assembly.elem_uniaxial_state_ids[material_offset]
            var gap = state.uniaxial_states[id].gate_gap.value()
            beta = (factors[1] if gap[0] < tolerance else 0.0) + (
                factors[3] if gap[1] < tolerance else 0.0
            )
        for m in range(count):
            var id = assembly.elem_uniaxial_state_ids[material_offset + m]
            ref material = assembly.uniaxial_defs[assembly.uniaxial_state_defs[id]]
            var tangent = beta * state.uniaxial_states[id].tangent_c + factors[
                2
            ] * uni_mat_initial_tangent(material)
            if link:
                basic[m * count + m] = tangent
            else:
                var row = _zero_length_row(_elem_dir(elem, m), ndm, half, trans)
                for i in range(width):
                    for j in range(width):
                        stiffness[i * width + j] += tangent * row[i] * row[j]
        if link:
            stiffness = link_global_matrix(
                elem,
                half,
                ndm,
                _two_node_link_tgl(ndm, half, trans),
                _two_node_link_tlb(ndm, half, elem, length),
                basic,
            )
    elif frame and (beta != 0.0 or factors[2] != 0.0):
        ref sec = assembly.typed_sections_by_id[elem.section]
        var scale = beta + factors[2]
        if ndm == 2:
            beam2d_global_stiffness_flat(
                sec.E,
                sec.A,
                sec.I,
                a.x,
                a.y,
                b.x,
                b.y,
                stiffness,
            )
            for i in range(len(stiffness)):
                stiffness[i] *= scale
        else:
            var matrix = beam3d_global_stiffness(
                sec.E,
                sec.A,
                sec.Iy,
                sec.Iz,
                sec.G,
                sec.J,
                a.x,
                a.y,
                a.z,
                b.x,
                b.y,
                b.z,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
            )
            for i in range(width):
                for j in range(width):
                    stiffness[i * width + j] = scale * matrix[i][j]

    var include_inertia = reaction_flag == 1 or (
        reaction_flag == 0 and (beam_response == "" or beam_response == "beamDynamic total")
    )
    var sign = -1.0 if beam_response == "beamDynamic inertia" else 1.0
    for i in range(width):
        for j in range(width):
            var dof = dofs[first + j]
            var accel = acceleration[dof] if include_inertia and dof < len(acceleration) else 0.0
            accel += excitation_factor * ground[j]
            var speed = velocity[dof] if dof < len(velocity) else 0.0
            force[i] += local_mass[i * width + j] * (accel + sign * factors[0] * speed)
            force[i] += sign * stiffness[i * width + j] * speed
    # Reaction assembly uses the full element DOF map.
    if elem.link_reduced_1d and reaction_flag == 0:
        force[1] = force[half]
        force.resize(2, 0.0)


def zero_length_rayleigh_response(
    model: AnalysisModel,
    state: AssemblyState,
    index: Int,
    displacement: List[Float64],
    velocity: List[Float64],
    damping: RayleighInput,
) raises -> List[Float64]:
    ref elem = model.assembly.typed_elements[index]
    if elem.type != "zeroLength" and not elem.vertical_gate:
        return []
    var values = List[Float64](length=elem.dof_count, fill=0.0)
    if elem.damp_material_count > 0 and len(velocity) > 0:
        ref assembly = model.assembly
        ref a = assembly.typed_nodes[elem.node_index_1]
        ref b = assembly.typed_nodes[elem.node_index_2]
        var axes = link_orientation_matrix(
            assembly.ndm,
            a.x,
            a.y,
            a.z,
            b.x,
            b.y,
            b.z,
            elem.has_orient_x,
            elem.orient_x_1,
            elem.orient_x_2,
            elem.orient_x_3,
            elem.has_orient_y,
            elem.orient_y_1,
            elem.orient_y_2,
            elem.orient_y_3,
            False,
        )
        var half = elem.dof_count // 2
        var relative_velocity = _zero_length_relative_dofs(elem, velocity)
        for i in range(elem.damp_material_count):
            var row = _zero_length_row(_elem_dir(elem, i), assembly.ndm, half, axes)
            var speed = _zero_length_projection(row, relative_velocity, half)
            var force = speed * assembly.typed_materials_by_id[_elem_damp_material(elem, i)].E
            for j in range(elem.dof_count):
                values[j] += row[j] * force
        if elem.link_reduced_1d:
            values[1] = values[elem.dof_count // 2]
            values.resize(2, 0.0)
    elif elem.do_rayleigh and len(velocity) > 0:
        var acceleration = List[Float64](length=len(velocity), fill=0.0)
        dynamic_element_force(
            model,
            state,
            index,
            values,
            displacement,
            velocity,
            velocity,
            acceleration,
            damping,
            [],
            0.0,
        )
    elif elem.link_reduced_1d:
        values.resize(2, 0.0)
    return values^


def feap_truss_damping_response(
    model: AnalysisModel,
    index: Int,
    velocity: List[Float64],
    damping: RayleighInput,
    inertia: Bool,
) -> List[Float64]:
    if len(velocity) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    ref assembly = model.assembly
    ref elem = assembly.typed_elements[index]
    ref a = assembly.typed_nodes[elem.node_index_1]
    ref b = assembly.typed_nodes[elem.node_index_2]
    var dx = b.x - a.x
    var dy = b.y - a.y
    var length = sqrt(dx * dx + dy * dy)
    var x = dx / length
    var y = dy / length
    var offset = assembly.elem_dof_offsets[index]
    ref dofs = assembly.elem_dof_pool
    var speed = x * (velocity[dofs[offset + 2]] - velocity[dofs[offset]])
    speed += y * (velocity[dofs[offset + 3]] - velocity[dofs[offset + 1]])
    var factors = _rayleigh_coefficients(elem, damping, False)
    var beta = factors[1] + factors[2] + factors[3]
    var force = beta * elem.feap_modulus * elem.area * speed / length
    if inertia:
        force = -force
    return [-x * force, -y * force, x * force, y * force]


def zero_length_contact_values(
    model: AnalysisModel,
    state: AssemblyState,
    index: Int,
    u: List[Float64],
    velocity: List[Float64],
    damping: RayleighInput,
    response: String,
) -> List[Float64]:
    ref elem = model.assembly.typed_elements[index]
    var matrix: List[Float64] = []
    var committed: List[Float64] = []
    var factors = _rayleigh_coefficients(elem, damping, False)
    var width = elem.dof_count
    var initial: List[Float64] = []
    if factors[3] != 0.0 and response in ["contact damping", "contact inertia"]:
        # Contact commits bypass Element::commitState.
        initial.resize(len(u), 0.0)
    if elem.type == "zeroLengthContact2D":
        var contact = state.shell_cache.zero_length_contacts[
            state.shell_cache.zero_length_contact_index[index]
        ].copy()
        _ = contact.evaluate(u, True, matrix)
        if response == "contact pressure":
            return [contact.pressure]
        if response == "contact gap":
            return [contact.gap]
        if len(initial):
            contact.stick = 0.0
            _ = contact.evaluate(initial, True, committed)
    elif elem.type in ["zeroLengthContactNTS2D", "zeroLengthInterface2D"]:
        var contact = state.shell_cache.segment_contacts[
            state.shell_cache.segment_contact_index[index]
        ].copy()
        if response == "contact pressure":
            return contact.pressure.copy()
        if response == "contact gap":
            return contact.normal_gap.copy()
        _ = contact.evaluate(u, True, matrix)
        if len(initial):
            for i in range(len(contact.stick)):
                contact.stick[i] = 0.0
            _ = contact.evaluate(initial, True, committed)
    else:
        var contact = state.shell_cache.spatial_contacts[
            state.shell_cache.spatial_contact_index[index]
        ].copy()
        _ = contact.evaluate(u, True, matrix)
        if len(initial):
            contact.stick1 = 0.0
            contact.stick2 = 0.0
            _ = contact.evaluate(initial, True, committed)
    if response == "contact stiffness":
        return matrix^
    var values = List[Float64](length=width, fill=0.0)
    if len(velocity) == 0:
        return values^
    var beta = factors[1] + factors[2]
    var offset = model.assembly.elem_dof_offsets[index]
    ref dofs = model.assembly.elem_dof_pool
    for i in range(width):
        for j in range(width):
            var term = beta * matrix[i * width + j]
            if factors[3] != 0.0:
                term += factors[3] * committed[i * width + j]
            values[i] += term * velocity[dofs[offset + j]]
        if response == "contact inertia":
            values[i] = -values[i]
    return values^
