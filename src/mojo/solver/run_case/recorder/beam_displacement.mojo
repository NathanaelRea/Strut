from std.math import sqrt
from elements.beam3d import _beam3d_rotation
from elements.beam_integration import beam_integration_rule
from elements.force_beam_column_cbdi import _curvature_influence
from solver.run_case.input_types import ElementInput, NodeInput, SectionInput
from tag_types import ElementTypeTag, GeomTransfTag


def beam_has_point_displacement(elem: ElementInput, section: SectionInput, arbitrary: Bool) -> Bool:
    if elem.type_tag == ElementTypeTag.ForceBeamColumn2d:
        return (
            not elem.thermal_beam
            and not section.elastic_force
            and not section.mixed_elastic
            and not section.mixed_fiber
        )
    if elem.type_tag == ElementTypeTag.ForceBeamColumn3d:
        return not arbitrary or not (section.mixed_elastic or section.mixed_fiber)
    return False


def displacement_stations(
    elem: ElementInput, section: SectionInput, length: Float64
) -> List[Float64]:
    var locations: List[Float64] = []
    if section.hinge_radau.is_defined():
        for i in range(elem.num_int_pts):
            locations.append(section.hinge_radau.xi_weight(i, length)[0])
    elif section.mixed_quadrature.count != 0:
        for i in range(section.mixed_quadrature.count):
            locations.append(section.mixed_quadrature.locations[i])
    else:
        var weights: List[Float64] = []
        beam_integration_rule(elem.integration, elem.num_int_pts, locations, weights)
    return locations^


def beam_curvature_displacement(
    elem: ElementInput,
    a: NodeInput,
    b: NodeInput,
    node_i: List[Float64],
    node_j: List[Float64],
    stations: List[Float64],
    curvature_z: List[Float64],
    curvature_y: List[Float64],
    xi: Float64,
    local: Bool,
    influence_row: List[Float64] = [],
) -> List[Float64]:
    if elem.geom_tag == GeomTransfTag.Corotational:
        return [0.0, 0.0, 0.0]
    var dx = b.x - a.x
    var dy = b.y - a.y
    var dz = b.z - a.z
    var length = sqrt(dx * dx + dy * dy + dz * dz)
    var computed: List[List[Float64]] = []
    if not len(influence_row):
        computed = _curvature_influence(stations, length, [xi])
    var correction_y = 0.0
    var correction_z = 0.0
    for i in range(len(stations)):
        var weight = influence_row[i] if len(influence_row) else computed[0][i]
        correction_y += weight * curvature_z[i]
        correction_z -= weight * curvature_y[i]
    if elem.type_tag == ElementTypeTag.ForceBeamColumn2d:
        # The 2D response always uses global axes.
        return [
            (1.0 - xi) * node_i[0] + xi * node_j[0] - dy / length * correction_y,
            (1.0 - xi) * node_i[1] + xi * node_j[1] + dx / length * correction_y,
            0.0,
        ]
    var rotation = _beam3d_rotation(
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
    var globals = List[Float64](length=3, fill=0.0)
    for i in range(3):
        globals[i] = (1.0 - xi) * node_i[i] + xi * node_j[i]
    if local:
        var result: List[Float64] = [0.0, correction_y, correction_z]
        for i in range(3):
            for j in range(3):
                result[i] += rotation[i][j] * globals[j]
        return result^
    for i in range(3):
        globals[i] += rotation[1][i] * correction_y + rotation[2][i] * correction_z
    return globals^


def beam_section_displacements(
    elem: ElementInput,
    a: NodeInput,
    b: NodeInput,
    section: SectionInput,
    node_i: List[Float64],
    node_j: List[Float64],
    curvature_z: List[Float64],
    curvature_y: List[Float64],
    local: Bool,
) -> List[Float64]:
    if elem.geom_tag == GeomTransfTag.Corotational:
        return List[Float64](length=3 * elem.num_int_pts, fill=0.0)
    var length = sqrt((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2)
    var stations = displacement_stations(elem, section, length)
    var influence = _curvature_influence(stations, length)
    var values: List[Float64] = []
    for i in range(len(stations)):
        var displacement = beam_curvature_displacement(
            elem,
            a,
            b,
            node_i,
            node_j,
            stations,
            curvature_z,
            curvature_y,
            stations[i],
            local,
            influence[i],
        )
        for component in displacement:
            values.append(component)
    return values^
