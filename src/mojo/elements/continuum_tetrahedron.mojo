"""OpenSees simplex quadrature for the four- and ten-node tetrahedra."""

from std.collections import Array, List
from std.math import sqrt
from std.os import abort


comptime _Point = SIMD[DType.float64, 4]


@fieldwise_init
struct TetrahedronQuadraturePoint(Movable):
    var shape: List[_Point]
    var weight: Float64
    var determinant: Float64


def _cross(a: _Point, b: _Point) -> _Point:
    return _Point(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def tetrahedron_quadrature(coords: List[_Point]) -> List[TetrahedronQuadraturePoint]:
    var cofactors = Array[_Point, 4](fill=_Point(0.0))
    var e1 = coords[1] - coords[0]
    var e2 = coords[2] - coords[0]
    var e3 = coords[3] - coords[0]
    cofactors[1] = _cross(e2, e3)
    cofactors[2] = _cross(e3, e1)
    cofactors[3] = _cross(e1, e2)
    cofactors[0] = -(cofactors[1] + cofactors[2] + cofactors[3])
    var base_det = (e1 * cofactors[1]).reduce_add()
    var points: List[TetrahedronQuadraturePoint] = []
    if len(coords) == 4:
        if base_det == 0.0:
            abort("singular FourNodeTetrahedron Jacobian")
        var shape: List[_Point] = []
        for a in range(4):
            var g = cofactors[a] / base_det
            shape.append(_Point(0.25, g[0], g[1], g[2]))
        points.append(TetrahedronQuadraturePoint(shape^, base_det / 6.0, base_det))
        return points^

    var alpha = (5.0 + 3.0 * sqrt(5.0)) / 20.0
    var beta = (5.0 - sqrt(5.0)) / 20.0
    # OpenSees interchanges the last two midside nodes.
    var starts: Array[Int, 6] = [0, 1, 2, 0, 2, 1]
    var ends: Array[Int, 6] = [1, 2, 0, 3, 3, 3]
    for gp in range(4):
        var zeta = Array[Float64, 4](fill=beta)
        if gp < 3:
            zeta[gp] = alpha
        zeta[3] = 1.0 - zeta[0] - zeta[1] - zeta[2]
        var derivatives = Array[_Point, 10](fill=_Point(0.0))
        var values = Array[Float64, 10](fill=0.0)
        for a in range(4):
            values[a] = zeta[a] * (2.0 * zeta[a] - 1.0)
            derivatives[a][a] = 4.0 * zeta[a] - 1.0
        for edge in range(6):
            var a = starts[edge]
            var b = ends[edge]
            values[4 + edge] = 4.0 * zeta[a] * zeta[b]
            derivatives[4 + edge][a] = 4.0 * zeta[b]
            derivatives[4 + edge][b] = 4.0 * zeta[a]

        var jacobian = Array[_Point, 4](fill=_Point(0.0))
        for a in range(10):
            for d in range(4):
                jacobian[d] += coords[a] * derivatives[a][d]
        var det = (
            (jacobian[1] - jacobian[0])
            * _cross(jacobian[2] - jacobian[0], jacobian[3] - jacobian[0])
        ).reduce_add()
        if det == 0.0:
            abort("singular TenNodeTetrahedron Jacobian")
        var shape: List[_Point] = []
        for a in range(10):
            # The source combines affine corner cofactors with the
            # quadratic Jacobian determinant, even for curved edges.
            var g = _Point(0.0)
            for d in range(4):
                g += derivatives[a][d] * cofactors[d]
            g /= det
            shape.append(_Point(values[a], g[0], g[1], g[2]))
        # The source divides the determinant by six before applying 1/24.
        points.append(TetrahedronQuadraturePoint(shape^, det / 144.0, det))
    return points^
