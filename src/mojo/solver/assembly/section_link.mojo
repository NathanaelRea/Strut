from std.math import sqrt
from std.os import abort

from elements.link import link_orientation_matrix
from materials import UniMaterialDef, UniMaterialState, uni_mat_initial_tangent
from sections import FiberCell
from sections.fiber2d import FiberSection2dDef
from sections.fiber3d import FiberSection3dDef
from solver.assembly.stiffness_internal_links import (
    _LinkMatrix,
    _LinkVector,
    _matrix_link_local,
    _matrix_link_relative,
    _two_node_link_add_pdelta_forces,
    _two_node_link_add_pdelta_stiff,
    _two_node_link_tgl,
    _two_node_link_tlb,
    link_global_matrix,
)
from solver.assembly.stiffness_internal_shared import _elem_dir
from solver.run_case.helpers import eval_zero_length_section2d, eval_zero_length_section3d
from solver.run_case.input_types import ElementInput, NodeInput, SectionInput


def _initial_fiber_section_tangent(
    cells: List[FiberCell],
    materials: List[UniMaterialDef],
    offset: Int,
    count: Int,
    y_bar: Float64,
    z_bar: Float64,
) -> Tuple[Float64, Float64, Float64, Float64, Float64, Float64]:
    var k11 = 0.0
    var k12 = 0.0
    var k13 = 0.0
    var k22 = 0.0
    var k23 = 0.0
    var k33 = 0.0
    for i in range(offset, offset + count):
        ref cell = cells[i]
        var y = cell.y - y_bar
        var z = cell.z - z_bar
        var axial = uni_mat_initial_tangent(materials[cell.def_index]) * cell.area
        var bending_y = z * axial
        var bending_z = -y * axial
        k11 += axial
        k12 += bending_y
        k13 += bending_z
        k22 += bending_y * z
        k23 += bending_z * z
        k33 += bending_z * -y
    return (k11, k12, k13, k22, k23, k33)


def section_link_directions(section: SectionInput, ndm: Int) -> List[Int]:
    # Keep the section's response order for recorders and map each code to a local DOF.
    if section.type == "AggregatorSection2d" or section.type == "AggregatorSection3d":
        var directions: List[Int] = []
        var dofs = [
            section.axial_material,
            section.shear_y_material,
            section.shear_z_material,
            section.torsion_material,
            section.moment_y_material,
            section.flexural_material,
        ]
        for index in range(6):
            var direction = section.aggregator_order[index]
            if direction == 0:
                break
            directions.append(3 if direction == 6 and ndm == 2 else direction)
        if len(directions) != 0:
            return directions^
        for i in range(6):
            if dofs[i] >= 0:
                directions.append(3 if i == 5 and ndm == 2 else i + 1)
        return directions^
    if section.type in ["ElasticSection2d", "FiberSection2d"]:
        if section.elastic_frame_form == "Shear" or section.shear_rigidity_y != 0.0:
            return [1, 3, 2]
        return [1, 3]
    if section.elastic_frame_form == "Tube":
        return [1, 6, 5, 4, 2, 3]
    if (
        section.elastic_frame_form == "Shear"
        or section.shear_rigidity_y != 0.0
        or section.shear_rigidity_z != 0.0
    ):
        return [1, 6, 2, 5, 3, 4]
    return [1, 6, 5, 4]


def _section_link_geometry(
    element: ElementInput, nodes: List[NodeInput], ndm: Int, displacements: List[Float64]
) -> Tuple[_LinkMatrix, _LinkMatrix, _LinkVector, _LinkVector, Float64, List[Float64]]:
    var ndf = element.dof_count // 2
    ref a = nodes[element.node_index_1]
    ref b = nodes[element.node_index_2]
    var dx = b.x - a.x
    var dy = b.y - a.y
    var dz = b.z - a.z
    var length = sqrt(dx * dx + dy * dy + dz * dz)
    var coincident = length == 0.0
    var reduced = element.link_reduced_1d or ndm == 1
    if coincident and not element.has_orient_x and not reduced:
        abort("coincident twoNodeLinkSection nodes require a local x axis")
    var aligned_y = dx == 0.0 and dz == 0.0 and dy != 0.0
    var trans = link_orientation_matrix(
        ndm,
        a.x,
        a.y,
        a.z,
        b.x,
        b.y,
        b.z,
        element.has_orient_x if not reduced else True,
        element.orient_x_1 if not reduced else 1.0,
        element.orient_x_2 if not reduced else 0.0,
        element.orient_x_3 if not reduced else 0.0,
        ndm == 3,
        element.orient_y_1 if element.has_orient_y else (
            (-1.0 if dy > 0.0 else 1.0) if aligned_y else 0.0
        ),
        element.orient_y_2 if element.has_orient_y else (0.0 if aligned_y else 1.0),
        element.orient_y_3 if element.has_orient_y else 0.0,
        True,
    )
    var tgl = _two_node_link_tgl(ndm, ndf, trans)
    var tlb = _two_node_link_tlb(ndm, ndf, element, length)
    var local_displacement = _matrix_link_local(element, tgl, displacements)
    var basic_deformation = _matrix_link_relative(element, tlb, local_displacement)
    var axes: List[Float64] = []
    for i in range(3):
        for j in range(3):
            axes.append(trans[i][j])
    return (tgl^, tlb^, local_displacement^, basic_deformation^, length, axes^)


@fieldwise_init
struct SectionLinkResponse(Movable):
    var global_force: List[Float64]
    var local_force: List[Float64]
    var basic_force: List[Float64]
    var local_displacement: List[Float64]
    var basic_deformation: List[Float64]
    var axes: List[Float64]
    var tangent: List[Float64]


def section_link_response(
    element: ElementInput,
    section: SectionInput,
    nodes: List[NodeInput],
    ndm: Int,
    displacements: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    state_ids: List[Int],
    state_offset: Int,
    state_count: Int,
    fiber2d_index: List[Int],
    mut fiber2d: List[FiberSection2dDef],
    fiber3d_index: List[Int],
    mut fiber3d: List[FiberSection3dDef],
    initial_tangent: Bool = False,
    fiber2d_cells: List[FiberCell] = List[FiberCell](),
    fiber3d_cells: List[FiberCell] = List[FiberCell](),
) raises -> SectionLinkResponse:
    var ndf = element.dof_count // 2
    var geometry = _section_link_geometry(element, nodes, ndm, displacements)
    ref tgl = geometry[0]
    ref tlb = geometry[1]
    ref local_displacement = geometry[2]
    var basic_deformation = geometry[3].copy()
    var length = geometry[4]
    var axes = geometry[5].copy()
    # OpenSees applies the inverse length to the deformation and tangent once.
    # The resisting force uses the unscaled local-to-basic transformation.
    var scale = 1.0 if length == 0.0 else 1.0 / length
    var deformation = Array[Float64, 6](fill=0.0)
    for i in range(element.dir_count):
        basic_deformation[i] *= scale
        deformation[_elem_dir(element, i) - 1] = basic_deformation[i]

    var force = List[Float64]()
    force.resize(6, 0.0)
    var tangent = List[Float64]()
    tangent.resize(36, 0.0)
    if section.type in ["ElasticSection3d", "FiberSection3d", "AggregatorSection3d"]:
        eval_zero_length_section3d(
            section,
            element.section,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            state_ids,
            state_offset,
            state_count,
            fiber3d_index,
            fiber3d,
            deformation[0],
            deformation[1],
            deformation[2],
            deformation[3],
            deformation[4],
            deformation[5],
            force,
            tangent,
        )
    else:
        var response = eval_zero_length_section2d(
            section,
            element.section,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            state_ids,
            state_offset,
            state_count,
            fiber2d_index,
            fiber2d,
            deformation[0],
            deformation[1],
            deformation[2],
        )
        force[0] = response[0]
        force[1] = response[1]
        force[2] = response[2]
        tangent[0] = response[3]
        tangent[2] = response[4]
        tangent[12] = response[4]
        tangent[14] = response[5]
        tangent[7] = response[6]

    if initial_tangent:
        if section.type == "FiberSection2d":
            ref definition = fiber2d[fiber2d_index[element.section]]
            var k = _initial_fiber_section_tangent(
                fiber2d_cells,
                uniaxial_defs,
                definition.fiber_offset,
                definition.fiber_count,
                definition.y_bar,
                0.0,
            )
            tangent[0] = k[0]
            tangent[2] = k[2]
            tangent[12] = k[2]
            tangent[14] = k[5]
        elif section.type == "FiberSection3d":
            ref definition = fiber3d[fiber3d_index[element.section]]
            var k = _initial_fiber_section_tangent(
                fiber3d_cells,
                uniaxial_defs,
                definition.fiber_offset,
                definition.fiber_count,
                definition.y_bar,
                definition.z_bar,
            )
            tangent[0] = k[0]
            tangent[4] = k[1]
            tangent[5] = k[2]
            tangent[24] = k[1]
            tangent[28] = k[3]
            tangent[29] = k[4]
            tangent[30] = k[2]
            tangent[34] = k[4]
            tangent[35] = k[5]
        elif section.type in ["AggregatorSection2d", "AggregatorSection3d"]:
            var channels = [
                section.axial_material,
                section.shear_y_material,
                section.shear_z_material,
                section.torsion_material,
                section.moment_y_material,
                section.flexural_material,
            ]
            var index = state_offset
            for i in range(len(channels)):
                if channels[i] >= 0:
                    var direction = 2 if i == 5 and section.type == "AggregatorSection2d" else i
                    var material = uniaxial_state_defs[state_ids[index]]
                    tangent[7 * direction] = uni_mat_initial_tangent(uniaxial_defs[material])
                    index += 1

    var q = _LinkVector(fill=0.0)
    var k_basic: List[Float64] = []
    var basic_force: List[Float64] = []
    var deformation_output: List[Float64] = []
    for i in range(element.dir_count):
        var dir_i = _elem_dir(element, i) - 1
        q[i] = force[dir_i]
        basic_force.append(q[i])
        deformation_output.append(basic_deformation[i])
        for j in range(element.dir_count):
            k_basic.append(scale * tangent[6 * dir_i + _elem_dir(element, j) - 1])

    var global_tangent = link_global_matrix(element, ndf, ndm, tgl, tlb, k_basic)
    var local_force = _LinkVector(fill=0.0)
    for i in range(element.dof_count):
        for j in range(element.dir_count):
            local_force[i] += tlb[j][i] * q[j]
    _two_node_link_add_pdelta_forces(ndm, ndf, element, length, local_displacement, q, local_force)
    if element.has_pdelta and not initial_tangent:
        var geometric = _LinkMatrix(fill=_LinkVector(fill=0.0))
        _two_node_link_add_pdelta_stiff(ndm, ndf, element, length, q, geometric)
        for i in range(element.dof_count):
            for j in range(element.dof_count):
                for k in range(element.dof_count):
                    if tgl[k][i] == 0.0:
                        continue
                    for l in range(element.dof_count):
                        global_tangent[i * element.dof_count + j] += (
                            tgl[k][i] * geometric[k][l] * tgl[l][j]
                        )
    var global_force: List[Float64] = []
    var local_force_output: List[Float64] = []
    var local_displacement_output: List[Float64] = []
    for i in range(element.dof_count):
        local_force_output.append(local_force[i])
        local_displacement_output.append(local_displacement[i])
        var value = 0.0
        for j in range(element.dof_count):
            value += tgl[j][i] * local_force[j]
        global_force.append(value)
    return SectionLinkResponse(
        global_force^,
        local_force_output^,
        basic_force^,
        local_displacement_output^,
        deformation_output^,
        axes^,
        global_tangent^,
    )
