from std.utils import StaticTuple
from elements.beam3d import (
    _beam3d_rotation,
    _beam3d_transform_matrix,
    _beam3d_transform_u_global_to_local,
)
from elements.force_beam_column3d import (
    Beam3dVec12,
    ForceBeamColumn3dScratch,
    _force_beam_column3d_basic_state,
)
from elements.corotational3d import Corotational3dState, Corotational3dTrial
from tag_types import GeomTransfTag
from elements.beam_integration import beam_integration_rule
from solver.run_case.input_types import ElementInput, NodeInput, SectionInput
from .beam_matrices import beam_length


def beam_section_tag_values(elem: ElementInput) -> List[Float64]:
    var tags: List[Float64] = []
    for tag in elem.beam_section_tags:
        tags.append(Float64(tag))
    return tags^


def beam_geometry_values(
    elem: ElementInput,
    nodes: List[NodeInput],
    sections: List[SectionInput],
    u: List[Float64],
    response: String,
) -> List[Float64]:
    if response == "beamGeometry offsets":
        # The beam builder accepts only zero joint offsets for these element types.
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    if response == "beamGeometry sectionTags":
        return beam_section_tag_values(elem)
    if response == "beamGeometry cbdiDisplacements":
        # OpenSees leaves Information::theDouble uninitialized. Use the station
        # seen in isolated 3.8.0 queries.
        # At xi = 0 the curvature influence vanishes.
        if elem.geom_tag == GeomTransfTag.Corotational:
            return [0.0, 0.0, 0.0]
        var spatial = elem.type == "forceBeamColumn3d"
        var offset = elem.node_index_1 * (6 if spatial else 3)
        return [u[offset], u[offset + 1], u[offset + 2] if spatial else 0.0]
    if response == "beamGeometry dcurvdh":
        return List[Float64](length=elem.num_int_pts, fill=0.0)
    if response == "beamGeometry dvdh":
        return [0.0] if elem.geom_tag == GeomTransfTag.PDelta else [0.0, 0.0, 0.0]
    var length = beam_length(elem, nodes)
    if response in ["beamGeometry integrationPoints", "beamGeometry integrationWeights"]:
        var want_points = response == "beamGeometry integrationPoints"
        ref section = sections[elem.section]
        if section.hinge_radau.is_defined():
            var values: List[Float64] = []
            for i in range(elem.num_int_pts):
                var (point, weight) = section.hinge_radau.xi_weight(i, length)
                values.append(length * (point if want_points else weight))
            return values^
        ref quadrature = section.mixed_quadrature
        if quadrature.count:
            var values: List[Float64] = []
            for i in range(quadrature.count):
                values.append(
                    length * (quadrature.locations[i] if want_points else quadrature.weights[i])
                )
            return values^
        var points: List[Float64] = []
        var weights: List[Float64] = []
        beam_integration_rule(elem.integration, elem.num_int_pts, points, weights)
        var values = points^ if want_points else weights^
        for i in range(len(values)):
            values[i] *= length
        return values^

    ref first = nodes[elem.node_index_1]
    ref last = nodes[elem.node_index_2]
    if elem.type.endswith("3d"):
        var axes = _beam3d_rotation(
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
        )
        var axis = 0 if response == "beamGeometry x" else 1 if response == "beamGeometry y" else 2
        return axes[axis].copy()

    var cosine = (last.x - first.x) / length
    var sine = (last.y - first.y) / length
    if response == "beamGeometry x":
        return [cosine, sine, 0.0]
    if response == "beamGeometry y":
        return [-sine, cosine, 0.0]
    return [0.0, 0.0, 1.0]


def beam_local_values(
    local_force: List[Float64], elem: ElementInput, nodes: List[NodeInput], response: String
) -> List[Float64]:
    if len(local_force) == 12 and response == "beamLocal basicForce":
        return [
            local_force[6],
            local_force[5],
            local_force[11],
            local_force[4],
            local_force[10],
            local_force[9],
        ]
    var length = beam_length(elem, nodes)
    if len(local_force) == 6:
        return [_inflection_point(local_force[2], local_force[5], length)]
    if len(local_force) == 12:
        return [
            _inflection_point(local_force[5], local_force[11], length),
            _inflection_point(local_force[4], local_force[10], length),
        ]
    return []


def _inflection_point(first: Float64, last: Float64, length: Float64) -> Float64:
    var sum = first + last
    return first / sum * length if abs(sum) > 2.220446049250313e-16 else 0.0


def beam_spatial_deformation(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    u: List[Float64],
    scratch: ForceBeamColumn3dScratch,
) -> List[Float64]:
    ref first = nodes[elem.node_index_1]
    ref last = nodes[elem.node_index_2]
    var axes = _beam3d_rotation(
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
    )
    var length = beam_length(elem, nodes)
    var displacement: List[Float64] = []
    for node in [elem.node_index_1, elem.node_index_2]:
        for i in range(6):
            displacement.append(u[6 * node + i])
    if elem.geom_tag == GeomTransfTag.Corotational:
        var reference = StaticTuple[Float64, 9](fill=0.0)
        for axis in range(3):
            for i in range(3):
                reference[3 * axis + i] = axes[axis][i]
        var state = (
            scratch.corotational_states[elem_index] if elem_index >= 0
            and elem_index < len(scratch.corotational_states) else Corotational3dState()
        )
        if elem.type == "forceBeamColumn3d":
            state.initialize_reference_axes(reference)
        state.update(displacement)
        var trial = Corotational3dTrial(
            reference,
            length,
            displacement,
            state,
            SIMD[DType.float64, 4](last.x - first.x, last.y - first.y, last.z - first.z, 0.0),
        )
        var values: List[Float64] = []
        for i in range(6):
            values.append(trial.basic[i])
        return values^
    var local = _beam3d_transform_u_global_to_local(_beam3d_transform_matrix(axes), displacement)
    var packed = Beam3dVec12(fill=0.0)
    for i in range(12):
        packed[i] = local[i]
    var (axial, mz_i, mz_j, my_i, my_j, torsion) = _force_beam_column3d_basic_state(
        packed, 1.0 / length
    )
    return [axial, mz_i, mz_j, my_i, my_j, torsion]
