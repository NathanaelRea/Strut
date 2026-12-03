from std.collections import Array
from std.os import abort

comptime OrthotropicProperties = Array[Float64, 9]
comptime OrthotropicTangent = Array[Float64, 36]


def elastic_orthotropic_tangent(p: OrthotropicProperties) -> OrthotropicTangent:
    var ex = p[0]
    var ey = p[1]
    var ez = p[2]
    var vxy = p[3]
    var vyz = p[4]
    var vzx = p[5]
    if min(ex, min(ey, ez)) <= 0.0 or min(p[6], min(p[7], p[8])) <= 0.0:
        abort("ElasticOrthotropic requires positive elastic and shear moduli")
    var vyx = vxy * ey / ex
    var vzy = vyz * ez / ey
    var vxz = vzx * ex / ez
    var d = (1.0 - vxy * vyx - vyz * vzy - vzx * vxz - 2.0 * vxy * vyz * vzx) / (ex * ey * ez)
    var tangent = OrthotropicTangent(fill=0.0)
    tangent[0] = (1.0 - vyz * vzy) / (ey * ez * d)
    tangent[7] = (1.0 - vzx * vxz) / (ez * ex * d)
    tangent[14] = (1.0 - vxy * vyx) / (ex * ey * d)
    tangent[6] = (vxy + vxz * vzy) / (ez * ex * d)
    tangent[12] = (vxz + vxy * vyz) / (ex * ey * d)
    tangent[13] = (vyz + vxz * vyx) / (ex * ey * d)
    tangent[1] = tangent[6]
    tangent[2] = tangent[12]
    tangent[8] = tangent[13]
    tangent[21] = p[6]
    tangent[28] = p[7]
    tangent[35] = p[8]
    return tangent^


def elastic_orthotropic_plane_stress_tangent(p: OrthotropicProperties) -> OrthotropicTangent:
    # The two Poisson ratios are independent inputs in this factory.
    var denominator = 1.0 - p[2] * p[3]
    var tangent = OrthotropicTangent(fill=0.0)
    tangent[0] = p[0] / denominator
    tangent[1] = p[3] * p[0] / denominator
    tangent[6] = p[2] * p[1] / denominator
    tangent[7] = p[1] / denominator
    tangent[21] = p[4]
    return tangent^


def orthotropic_plate_tangent(p: OrthotropicProperties) -> OrthotropicTangent:
    var tangent = elastic_orthotropic_tangent(p)
    for row in [0, 1]:
        for col in [0, 1]:
            tangent[6 * row + col] -= tangent[6 * row + 2] * tangent[12 + col] / tangent[14]
    return tangent^
