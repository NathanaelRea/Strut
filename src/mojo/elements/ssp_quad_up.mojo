from std.math import sqrt
from std.utils import StaticTuple

from elements.quad4 import PlaneMatrix
from elements.quad_up import QuadUPPoint, QuadUPShape


def ssp_quad_up_lumped_weights(
    x: QuadUPShape, y: QuadUPShape, thickness: Float64, center: QuadUPPoint
) -> StaticTuple[Float64, 4]:
    var j1 = ((x[1] - x[0]) * (y[2] - y[3]) + (x[2] - x[3]) * (y[0] - y[1])) / 24.0
    var j2 = ((x[0] - x[3]) * (y[2] - y[1]) + (x[2] - x[1]) * (y[3] - y[0])) / 24.0
    var result = StaticTuple[Float64, 4](fill=0.0)
    var sx = StaticTuple[Float64, 4](-1.0, 1.0, 1.0, -1.0)
    var sy = StaticTuple[Float64, 4](-1.0, -1.0, 1.0, 1.0)
    for i in range(4):
        result[i] = center.weight * 0.25 + thickness * (j1 * sx[i] + j2 * sy[i])
    return result


def ssp_quad_up_stabilization(
    x: QuadUPShape, y: QuadUPShape, center: QuadUPPoint, tangent: PlaneMatrix
) -> List[Float64]:
    var a = 0.25 * (-x[0] + x[1] + x[2] - x[3])
    var b = 0.25 * (-x[0] - x[1] + x[2] + x[3])
    var c = 0.25 * (-y[0] + y[1] + y[2] - y[3])
    var d = 0.25 * (-y[0] - y[1] + y[2] + y[3])
    var g1 = sqrt(a * a + c * c)
    var g2 = sqrt(b * b + d * d)
    var g1x = a / g1
    var g1y = c / g1
    var g2x = b / g2
    var g2y = d / g2
    var scale = center.weight / 3.0
    var ixx = scale * (g1x * g1x + g2x * g2x)
    var ixy = scale * (g1x * g1y + g2x * g2y)
    var iyy = scale * (g1y * g1y + g2y * g2y)
    var inv_det = 1.0 / (a * d - b * c)
    var r_x = d * inv_det
    var r_y = -b * inv_det
    var s_x = -c * inv_det
    var s_y = a * inv_det
    var hss = (ixx * s_x * s_x + ixy * r_x * s_x + iyy * r_x * r_x) * 0.25
    var htt = (ixx * s_y * s_y + ixy * r_y * s_y + iyy * r_y * r_y) * 0.25
    var hst = (ixx * s_y * s_x + ixy * (s_x * r_y + s_y * r_x) + iyy * r_y * r_x) * 0.25
    var modulus = tangent[0] - (tangent[1] + tangent[3]) + tangent[4]
    var gamma = StaticTuple[Float64, 4](fill=0.0)
    var h = StaticTuple[Float64, 4](1.0, -1.0, 1.0, -1.0)
    var hx = x[0] - x[1] + x[2] - x[3]
    var hy = y[0] - y[1] + y[2] - y[3]
    for i in range(4):
        gamma[i] = 0.25 * (h[i] - hx * center.dx[i] - hy * center.dy[i])
    var result: List[Float64] = []
    result.resize(144, 0.0)
    for i in range(4):
        for j in range(4):
            var offset = 36 * i + 3 * j
            var factor = modulus * gamma[i] * gamma[j]
            result[offset] = factor * hss
            result[offset + 1] = -factor * hst
            result[offset + 12] = -factor * hst
            result[offset + 13] = factor * htt
    return result^
