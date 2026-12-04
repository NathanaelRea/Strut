from std.collections import Array, List
from std.os import abort
from elements.continuum import ContinuumVector, _point
from elements.fluid_structure2d import AcousticMatrices


def acoustic_hex_matrices(
    points: List[ContinuumVector],
    bulk: Float64,
    density: Float64,
) -> AcousticMatrices:
    if bulk == 0.0 or density == 0.0:
        abort("AC3D8 requires nonzero fluid density and bulk modulus")
    var operators = AcousticMatrices(8)
    var axes: Array[Int, 3] = [0, 1, 2]
    var location = 0.5773502691896258
    for r in [-location, location]:
        for s in [-location, location]:
            for t in [-location, location]:
                var point = _point(points, axes, 3, r, s, t, 1.0)
                var pressure_weight = point.determinant / bulk
                var gradient_weight = point.determinant / density
                for i in range(8):
                    var ni = point.shape[i]
                    operators.mass[8 * i + i] += ni[0] * pressure_weight
                    for j in range(8):
                        var nj = point.shape[j]
                        operators.stiffness[8 * i + j] += gradient_weight * (
                            ni[1] * nj[1] + ni[2] * nj[2] + ni[3] * nj[3]
                        )
    return operators^
