from std.math import hypot, sqrt

from elements.beam_integration import beam_integration_rule
from elements.beam2d import _beam2d_transform_force_local_to_global_array
from elements.disp_beam_column2d import _beam2d_curvature_shape
from elements.force_beam_column3d import (
    Beam3dMat3,
    Beam3dVec12,
    _beam3d_rotation_into_static,
    _beam3d_transform_u_global_to_local_static,
    _beam3d_transform_f_local_to_global_static,
    _beam3d_add_axial_geometric_force,
)
from elements.utils import _beam2d_transform_u_global_to_local
from solver.run_case.analysis_context import AnalysisModel
from solver.run_case.input_types import SectionInput
from tag_types import GeomTransfTag


def beam_sensitivity_section_value(section: SectionInput, name: String) -> Float64:
    if name == "E":
        return section.E
    if name == "A":
        return section.A
    if name == "I":
        return section.I
    if name == "Iz":
        return section.Iz
    if name == "Iy":
        return section.Iy
    if name == "G":
        return section.G
    return section.J


def update_beam_sensitivity_section(mut section: SectionInput, name: String, value: Float64):
    if name == "E":
        section.E = value
    elif name == "A":
        section.A = value
    elif name == "I":
        section.I = value
    elif name == "Iz":
        section.Iz = value
    elif name == "Iy":
        section.Iy = value
    elif name == "G":
        section.G = value
    else:
        section.J = value


def add_elastic_beam_force_derivative(
    model: AnalysisModel, u: List[Float64], element: Int, name: String, mut force: List[Float64]
) -> Bool:
    if element < 0 or element >= len(model.assembly.elem_id_to_index):
        return False
    var index = model.assembly.elem_id_to_index[element]
    if index < 0:
        return False
    ref elem = model.assembly.typed_elements[index]
    if elem.sensitivity_beam_section < 0 and elem.type != "dispBeamColumn2d":
        return False
    if elem.geom_tag not in [
        GeomTransfTag.Linear,
        GeomTransfTag.PDelta,
    ]:
        return False
    ref section = model.assembly.typed_sections_by_id[elem.section]
    var spatial = model.assembly.ndm == 3
    if section.type != ("ElasticSection3d" if spatial else "ElasticSection2d"):
        return False
    ref first = model.assembly.typed_nodes[elem.node_index_1]
    ref last = model.assembly.typed_nodes[elem.node_index_2]
    var width = 12 if spatial else 6
    var offset = model.assembly.elem_dof_offsets[index]
    ref pool = model.assembly.elem_dof_pool
    var global_u = List[Float64](length=width, fill=0.0)
    for j in range(width):
        global_u[j] = u[pool[offset + j]]
    var xis: List[Float64] = []
    var weights: List[Float64] = []
    beam_integration_rule(elem.integration, elem.num_int_pts, xis, weights)

    var dx = last.x - first.x
    var dy = last.y - first.y
    var dz = last.z - first.z
    var length = sqrt(dx * dx + dy * dy + dz * dz) if spatial else hypot(dx, dy)
    var inv_length = 1.0 / length
    var derivative_ea = 0.0
    if name == "E":
        derivative_ea = section.A
    elif name == "A":
        derivative_ea = section.E

    var derivative_eiz = 0.0
    var derivative_eiy = 0.0
    if spatial:
        if name == "E":
            derivative_eiz = section.Iz
            derivative_eiy = section.Iy
        elif name == "Iz":
            derivative_eiz = section.E
        elif name == "Iy":
            derivative_eiy = section.E
        var derivative_gj = 0.0
        if name == "G":
            derivative_gj = section.J
        elif name == "J":
            derivative_gj = section.G
        var rotation = Beam3dMat3(fill=0.0)
        _beam3d_rotation_into_static(
            first.x,
            first.y,
            first.z,
            last.x,
            last.y,
            last.z,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
            rotation,
        )
        var local_u = Beam3dVec12(fill=0.0)
        var local_f = Beam3dVec12(fill=0.0)
        _beam3d_transform_u_global_to_local_static(rotation, global_u, local_u)
        var axial = derivative_ea * inv_length * (local_u[6] - local_u[0])
        local_f[0] = -axial
        local_f[6] = axial
        var torsion = derivative_gj * inv_length * (local_u[9] - local_u[3])
        local_f[3] = -torsion
        local_f[9] = torsion
        for p in range(len(xis)):
            var l = weights[p] * length
            var b1 = _beam2d_curvature_shape(1, inv_length, inv_length * inv_length, xis[p])
            var b2 = _beam2d_curvature_shape(2, inv_length, inv_length * inv_length, xis[p])
            var b3 = _beam2d_curvature_shape(5, inv_length, inv_length * inv_length, xis[p])
            var mz = (
                (b1 * (local_u[1] - local_u[7]) + b2 * local_u[5] + b3 * local_u[11])
                * derivative_eiz
                * l
            )
            var my = (
                (b1 * (local_u[2] - local_u[8]) - b2 * local_u[4] - b3 * local_u[10])
                * derivative_eiy
                * l
            )
            local_f[1] += b1 * mz
            local_f[5] += b2 * mz
            local_f[7] -= b1 * mz
            local_f[11] += b3 * mz
            local_f[2] += b1 * my
            local_f[4] -= b2 * my
            local_f[8] -= b1 * my
            local_f[10] -= b3 * my
        if elem.geom_tag == GeomTransfTag.PDelta:
            _beam3d_add_axial_geometric_force(local_f, local_u, axial, inv_length)
        _beam3d_transform_f_local_to_global_static(rotation, local_f, global_u)
        for j in range(12):
            force[pool[offset + j]] -= global_u[j]
    else:
        if name == "E":
            derivative_eiz = section.I
        elif name == "I":
            derivative_eiz = section.E
        var c = dx * inv_length
        var s = dy * inv_length
        var local_u: List[Float64] = []
        _beam2d_transform_u_global_to_local(c, s, global_u, local_u)
        var local_f = Array[Float64, 6](fill=0.0)
        var axial = derivative_ea * inv_length * (local_u[3] - local_u[0])
        local_f[0] = -axial
        local_f[3] = axial
        for p in range(len(xis)):
            var b1 = _beam2d_curvature_shape(1, inv_length, inv_length * inv_length, xis[p])
            var b2 = _beam2d_curvature_shape(2, inv_length, inv_length * inv_length, xis[p])
            var b3 = _beam2d_curvature_shape(5, inv_length, inv_length * inv_length, xis[p])
            var moment = (
                (b1 * (local_u[1] - local_u[4]) + b2 * local_u[2] + b3 * local_u[5])
                * derivative_eiz
                * weights[p]
                * length
            )
            local_f[1] += b1 * moment
            local_f[2] += b2 * moment
            local_f[4] -= b1 * moment
            local_f[5] += b3 * moment
        if elem.geom_tag == GeomTransfTag.PDelta:
            var shear = (local_u[1] - local_u[4]) * axial * inv_length
            local_f[1] += shear
            local_f[4] -= shear
        var global_f = _beam2d_transform_force_local_to_global_array(c, s, local_f)
        for j in range(6):
            force[pool[offset + j]] -= global_f[j]
    return True


def elastic_planar_section_deformation(
    model: AnalysisModel, element_index: Int, point: Int, u: List[Float64]
) raises -> Tuple[Float64, Float64]:
    ref element = model.assembly.typed_elements[element_index]
    ref first = model.assembly.typed_nodes[element.node_index_1]
    ref last = model.assembly.typed_nodes[element.node_index_2]
    var dx = last.x - first.x
    var dy = last.y - first.y
    var inv_length = 1.0 / hypot(dx, dy)
    var xis: List[Float64] = []
    var weights: List[Float64] = []
    beam_integration_rule(element.integration, element.num_int_pts, xis, weights)
    var xi = xis[point - 1]
    var offset = model.assembly.elem_dof_offsets[element_index]
    ref pool = model.assembly.elem_dof_pool
    var delta_x = u[pool[offset + 3]] - u[pool[offset]]
    var delta_y = u[pool[offset + 4]] - u[pool[offset + 1]]
    var axial = (dx * delta_x + dy * delta_y) * inv_length
    var angle = (-dy * delta_x + dx * delta_y) * inv_length * inv_length
    var curvature = (
        (6.0 * xi - 4.0) * (u[pool[offset + 2]] - angle)
        + (6.0 * xi - 2.0) * (u[pool[offset + 5]] - angle)
    ) * inv_length
    return (axial * inv_length, curvature)
