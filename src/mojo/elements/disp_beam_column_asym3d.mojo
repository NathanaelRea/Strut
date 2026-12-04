from elements.nd_beam_column import integrate_beam_section
from sections.nd_fiber import NDFiberSection, NDSectionResponse, SectionMatrix, SectionVector


def disp_asym_basic_response(
    mut section: NDFiberSection,
    offset: Int,
    length: Float64,
    xis: List[Float64],
    weights: List[Float64],
    basic: SectionVector,
    center: SIMD[DType.float64, 2],
) -> NDSectionResponse:
    var response = NDSectionResponse()
    var inverse = 1.0 / length
    var ys = center[0]
    var zs = center[1]
    var twist = inverse * basic[5]
    var axial = (
        4.0
        * (basic[1] * basic[1] + basic[2] * basic[2] + basic[3] * basic[3] + basic[4] * basic[4])
        - 2.0 * (basic[1] * basic[2] + basic[3] * basic[4])
    ) / 60.0
    for point in range(len(xis)):
        var xi = xis[point]
        var a_i = 1.0 + 3.0 * xi * xi - 4.0 * xi
        var a_j = 3.0 * xi * xi - 2.0 * xi
        var b_i = (6.0 * xi - 4.0) * inverse
        var b_j = (6.0 * xi - 2.0) * inverse
        var curvature_z = b_i * basic[1] + b_j * basic[2]
        var curvature_y = b_i * basic[3] + b_j * basic[4]
        var phi = xi * basic[5]
        var twist_offset = zs * (a_i * basic[1] + a_j * basic[2]) + ys * (
            a_i * basic[3] + a_j * basic[4]
        )
        var deformation: SectionVector = [
            inverse * basic[0] + axial + twist_offset * twist,
            curvature_z - curvature_y * phi,
            curvature_y + curvature_z * phi,
            0.5 * twist * twist,
            twist,
            0.0,
        ]
        var projection = SectionMatrix(fill=0.0)
        # The source transforms virtual axial displacement from the shear
        # center to the centroid. Its section update uses the raw basic state.
        projection[0] = inverse
        projection[1] = (4.0 * basic[1] - basic[2]) / 30.0 + zs * a_i * twist - ys * inverse
        projection[2] = (4.0 * basic[2] - basic[1]) / 30.0 + zs * a_j * twist + ys * inverse
        projection[3] = (4.0 * basic[3] - basic[4]) / 30.0 + ys * a_i * twist + zs * inverse
        projection[4] = (4.0 * basic[4] - basic[3]) / 30.0 + ys * a_j * twist - zs * inverse
        projection[5] = twist_offset * inverse
        projection[7] = b_i
        projection[8] = b_j
        projection[9] = -b_i * phi
        projection[10] = -b_j * phi
        projection[11] = -curvature_y * xi
        projection[13] = b_i * phi
        projection[14] = b_j * phi
        projection[15] = b_i
        projection[16] = b_j
        projection[17] = curvature_z * xi
        projection[23] = twist * inverse
        projection[29] = inverse

        var section_response = section.evaluate(offset + point * section.stride(), deformation)
        var measure = length * weights[point]
        integrate_beam_section(
            response, projection, section_response.force, section_response.tangent, 5, 6, measure
        )
        var axial_force = measure * section_response.force[0]
        var moment_z = measure * section_response.force[1]
        var moment_y = measure * section_response.force[2]
        var warping_moment = measure * section_response.force[3]
        for i in range(1, 5):
            response.tangent[7 * i] += axial_force * (4.0 / 30.0)
        response.tangent[8] -= axial_force / 30.0
        response.tangent[13] -= axial_force / 30.0
        response.tangent[22] -= axial_force / 30.0
        response.tangent[27] -= axial_force / 30.0
        var coupling: SectionVector = [
            0.0,
            moment_y * b_i * xi + axial_force * zs * a_i * inverse,
            moment_y * b_j * xi + axial_force * zs * a_j * inverse,
            -moment_z * b_i * xi + axial_force * ys * a_i * inverse,
            -moment_z * b_j * xi + axial_force * ys * a_j * inverse,
            0.0,
        ]
        for i in range(1, 5):
            response.tangent[6 * i + 5] += coupling[i]
            response.tangent[30 + i] += coupling[i]
        response.tangent[35] += warping_moment * inverse * inverse
    return response^
