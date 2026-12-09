from std.math import sqrt
from dense_linalg import invert_section_matrix
from elements.beam_integration import beam_integration_rule
from sections.nd_fiber import NDFiberSection, SectionMatrix, SectionVector
from solver.run_case.recorder.beam_displacement import displacement_stations
from solver.run_case.input_types import ElementInput, NodeInput, SectionInput
from tag_types import ElementTypeTag


def beam_section_codes(elem: ElementInput, section: SectionInput) -> List[Int]:
    if elem.type_tag not in [
        ElementTypeTag.ForceBeamColumn2d,
        ElementTypeTag.DispBeamColumn2d,
        ElementTypeTag.ForceBeamColumn3d,
        ElementTypeTag.DispBeamColumn3d,
    ]:
        return []
    if section.mixed_point_count != 0 or section.hinge_radau.is_defined():
        return []
    # Indices refer to the names table in sectionResponseType.
    if section.type in ["ElasticSection2d", "FiberSection2d"]:
        return [0, 1, 2] if section.nd_fiber or section.shear_rigidity_y != 0.0 else [0, 1]
    if section.type in ["ElasticSection3d", "FiberSection3d"]:
        if section.nd_fiber:
            return [0, 1, 3, 2, 4, 5]
        if section.shear_rigidity_y != 0.0 or section.shear_rigidity_z != 0.0:
            return [0, 1, 2, 3, 4, 5]
        return [0, 1, 3, 5]
    return []


def elastic_section_tangent(section: SectionInput, codes: List[Int]) -> SectionMatrix:
    var rigidities: SectionVector = [
        section.E * section.A,
        section.E * (section.I if section.type == "ElasticSection2d" else section.Iz),
        section.shear_rigidity_y,
        section.E * section.Iy,
        section.shear_rigidity_z,
        section.G * section.J,
    ]
    var matrix = SectionMatrix(fill=0.0)
    for i in range(len(codes)):
        matrix[7 * i] = rigidities[codes[i]]
    return matrix^


def flatten_beam_matrix(matrix: SectionMatrix, order: Int) -> List[Float64]:
    var values: List[Float64] = []
    for i in range(order):
        for j in range(order):
            values.append(matrix[6 * i + j])
    return values^


def planar_aggregator_codes(section: NDFiberSection) -> List[Int]:
    var codes: List[Int] = []
    for i in range(section.resultant_start):
        codes.append(i)
    for mode in section.resultant_materials:
        codes.append(mode.response)
    return codes^


def planar_aggregator_basic_stiffness(
    elem: ElementInput, section: NDFiberSection, offset: Int, length: Float64
) -> List[Float64]:
    var instance = offset // section.stride()
    if elem.type_tag == ElementTypeTag.ForceBeamColumn2d:
        # OpenSees returns kv from the last force-based element update.
        ref trial = section.beam_trial[instance]
        if trial:
            return flatten_beam_matrix(trial.value().response.tangent, 3)
        return List[Float64](length=9, fill=0.0)
    var points: List[SectionMatrix] = []
    for i in range(elem.num_int_pts):
        var tangent = section.responses[instance + i].tangent.copy()
        if len(section.resultant_group_orders) > 1:
            section.apply_nested_aggregator_workspace(tangent)
        points.append(tangent^)
    return integrate_beam_tangents(
        elem, planar_aggregator_codes(section), points, length, False, False
    )


def beam_length(elem: ElementInput, nodes: List[NodeInput]) -> Float64:
    ref a = nodes[elem.node_index_1]
    ref b = nodes[elem.node_index_2]
    var dx = b.x - a.x
    var dy = b.y - a.y
    var dz = b.z - a.z
    return sqrt(dx * dx + dy * dy + dz * dz)


def beam_section_at_location(
    elem: ElementInput, section: SectionInput, length: Float64, coordinate: Float64
) -> Int:
    if elem.num_int_pts <= 0 or length == 0.0:
        return 0
    var locations = displacement_stations(elem, section, length)
    # The OpenSees handlers keep both the normalized coordinate and the
    # current minimum in single precision.
    var x = Float64(Float32(Float64(Float32(coordinate)) / length))
    var nearest = 0
    var minimum = Float32(abs(locations[0] - x))
    for point in range(1, len(locations)):
        var distance = abs(locations[point] - x)
        if distance < Float64(minimum):
            nearest = point
            minimum = Float32(distance)
    return nearest + 1


def elastic_basic_matrix(section: SectionInput, length: Float64, spatial: Bool) -> List[Float64]:
    var axial = section.E * section.A / length
    if not spatial:
        var bending = section.E * section.I / length
        return [
            axial,
            0.0,
            0.0,
            0.0,
            4.0 * bending,
            2.0 * bending,
            0.0,
            2.0 * bending,
            4.0 * bending,
        ]
    var matrix = SectionMatrix(fill=0.0)
    matrix[0] = axial
    var mz = section.E * section.Iz / length
    var my = section.E * section.Iy / length
    matrix[7] = 4.0 * mz
    matrix[8] = 2.0 * mz
    matrix[13] = 2.0 * mz
    matrix[14] = 4.0 * mz
    matrix[21] = 4.0 * my
    matrix[22] = 2.0 * my
    matrix[27] = 2.0 * my
    matrix[28] = 4.0 * my
    matrix[35] = section.G * section.J / length
    return flatten_beam_matrix(matrix, 6)


def integrate_beam_tangents(
    elem: ElementInput,
    codes: List[Int],
    points: List[SectionMatrix],
    length: Float64,
    spatial: Bool,
    force_based: Bool,
) -> List[Float64]:
    var xis: List[Float64] = []
    var weights: List[Float64] = []
    beam_integration_rule(elem.integration, elem.num_int_pts, xis, weights)
    var order = 6 if spatial else 3
    var section_order = len(codes)
    var basic = SectionMatrix(fill=0.0)
    for p in range(elem.num_int_pts):
        var tangent = points[p].copy()
        if force_based:
            var flexibility = SectionMatrix(fill=0.0)
            if not invert_section_matrix(tangent, section_order, flexibility):
                return []
            tangent = flexibility^
        var axial = 1.0 if force_based else 1.0 / length
        var left = xis[p] - 1.0 if force_based else (6.0 * xis[p] - 4.0) / length
        var right = xis[p] if force_based else (6.0 * xis[p] - 2.0) / length
        var shear = 1.0 / length if force_based else 0.0
        var shape: List[SectionVector] = [
            [axial, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, left, right, 0.0, 0.0, 0.0],
            [0.0, shear, shear, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, left, right, 0.0],
            [0.0, 0.0, 0.0, -shear, -shear, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, axial],
        ]
        for a in range(section_order):
            if codes[a] < 0:
                continue
            for b in range(section_order):
                if codes[b] < 0:
                    continue
                var scale = weights[p] * length * tangent[6 * a + b]
                for i in range(order):
                    for j in range(order):
                        basic[6 * i + j] += scale * shape[codes[a]][i] * shape[codes[b]][j]
    if force_based:
        var tangent = SectionMatrix(fill=0.0)
        if not invert_section_matrix(basic, order, tangent):
            return []
        basic = tangent^
    return flatten_beam_matrix(basic, order)


def pack_beam_matrix(values: List[Float64], order: Int) -> SectionMatrix:
    var matrix = SectionMatrix(fill=0.0)
    for i in range(order):
        for j in range(order):
            matrix[6 * i + j] = values[order * i + j]
    return matrix^


def section_matrix_values(tangent: SectionMatrix, order: Int, flexibility: Bool) -> List[Float64]:
    if flexibility:
        var inverse = SectionMatrix(fill=0.0)
        if not invert_section_matrix(tangent, order, inverse):
            return []
        return flatten_beam_matrix(inverse, order)
    return flatten_beam_matrix(tangent, order)


def beam_section_index(elem: ElementInput, section: SectionInput, point: Int) -> List[Int]:
    if point < 1 or point > elem.num_int_pts:
        return []
    return beam_section_codes(elem, section)


def uniform_elastic_beam_matrix(
    elem: ElementInput, section: SectionInput, length: Float64
) -> List[Float64]:
    var spatial = section.type == "ElasticSection3d"
    if elem.type == "elasticBeamColumn2d" or elem.type == "elasticBeamColumn3d":
        if section.bending_z or section.bending_y or section.timoshenko:
            return []
        return elastic_basic_matrix(section, length, spatial)
    var codes = beam_section_codes(elem, section)
    if len(codes) == 0 or section.cbdi.enabled() or elem.axial_equilibrium:
        return []
    if section.integrated_shear or section.integrated_nonlinear:
        return []
    var points = List[SectionMatrix](
        length=elem.num_int_pts, fill=elastic_section_tangent(section, codes)
    )
    return integrate_beam_tangents(
        elem,
        codes,
        points,
        length,
        spatial,
        elem.type_tag in [ElementTypeTag.ForceBeamColumn2d, ElementTypeTag.ForceBeamColumn3d],
    )


def stored_force_beam_stiffness(
    elem: ElementInput,
    section: SectionInput,
    length: Float64,
    offset: Int,
    count: Int,
    basic_state: List[Float64],
) -> List[Float64]:
    var points = elem.num_int_pts
    if elem.type == "forceBeamColumn2d" and count >= 14 + 2 * points:
        var k = offset + 6 + 2 * points
        if basic_state[k + 7] != 0.0:
            return [
                basic_state[k],
                basic_state[k + 1],
                basic_state[k + 2],
                basic_state[k + 3],
                basic_state[k + 4],
                basic_state[k + 5],
                basic_state[k + 2],
                basic_state[k + 5],
                basic_state[k + 6],
            ]
    if elem.type == "forceBeamColumn3d" and count >= 37 + 3 * points:
        var k = offset + 11 + 3 * points
        if basic_state[k + 25] != 0.0:
            var values = List[Float64](length=36, fill=0.0)
            for i in range(5):
                for j in range(5):
                    values[6 * i + j] = basic_state[k + 5 * i + j]
            values[35] = section.G * section.J / length
            return values^
    return []
