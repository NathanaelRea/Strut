from std.math import cos, sin, sqrt
from elements.beam_integration import beam_integration_rule

comptime _Vector = SIMD[DType.float64, 4]
comptime _Matrix3 = Array[_Vector, 3]
comptime _Shape = SIMD[DType.float64, 8]


@fieldwise_init
struct IGALayer(Copyable, Movable):
    var modulus: _Matrix3
    var angle: Float64
    var thickness: Float64
    var density: Float64


@fieldwise_init
struct _QuadraturePoint(Copyable, Movable):
    var shapes: List[_Shape]
    var xx: Float64
    var xy: Float64
    var yy: Float64
    var measure: Float64
    var metric: _Vector
    var curvature: _Vector


@fieldwise_init
struct IGAShellInput(Copyable, Movable):
    var coordinates: List[_Vector]
    var points: List[_QuadraturePoint]
    var membrane: _Matrix3
    var coupling: _Matrix3
    var bending: _Matrix3
    var density: Float64
    var gravity: _Vector
    var nonlinear_geometry: Bool

    def stiffness(self, displacement: List[Float64], mut matrix: List[Float64]):
        _ = self.response(displacement, True, matrix)

    def response(
        self, displacement: List[Float64], form_tangent: Bool, mut matrix: List[Float64]
    ) -> List[Float64]:
        var coordinates = self.coordinates.copy()
        if len(displacement):
            for i in range(len(coordinates)):
                for j in range(3):
                    coordinates[i][j] += displacement[3 * i + j]
        var width = 3 * len(coordinates)
        var force = List[Float64](length=width, fill=0.0)
        if form_tangent:
            for i in range(width * width):
                matrix[i] = 0.0
        for i in range(len(self.points)):
            _add_response(
                self.points[i],
                coordinates,
                self.membrane,
                self.coupling,
                self.bending,
                self.nonlinear_geometry,
                form_tangent,
                force,
                matrix,
            )
        return force^

    def mass_and_gravity(mut self, mut mass: List[Float64], mut body_force: List[Float64]):
        var width = 3 * len(self.coordinates)
        mass.resize(width * width, 0.0)
        for point in self.points:
            for i in range(width):
                var body = self.density * point.measure * point.shapes[i // 3][0]
                body_force[i] += body * self.gravity[i % 3]
                for j in range(i % 3, width, 3):
                    mass[i * width + j] += body * point.shapes[j // 3][0]


def _dot(a: _Vector, b: _Vector) -> Float64:
    return (a * b).reduce_add()


def _cross(a: _Vector, b: _Vector) -> _Vector:
    return _Vector(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def _basis(knots: List[Float64], span: Int, degree: Int, coordinate: Float64) -> List[_Vector]:
    # Each row holds the basis value and its first and second derivatives.
    var previous = List[_Vector](length=degree + 2, fill=_Vector(0.0))
    previous[degree][0] = 1.0
    for order in range(1, degree + 1):
        var current = List[_Vector](length=degree + 2, fill=_Vector(0.0))
        for i in range(degree - order, degree + 1):
            var left = span - degree + i
            var left_width = knots[left + order] - knots[left]
            var right_width = knots[left + order + 1] - knots[left + 1]
            if left_width > 0:
                var inverse = 1.0 / left_width
                current[i] += (coordinate - knots[left]) * inverse * previous[i]
                current[i][1] += inverse * previous[i][0]
                current[i][2] += 2.0 * inverse * previous[i][1]
            if right_width > 0:
                var inverse = 1.0 / right_width
                current[i] += (knots[left + order + 1] - coordinate) * inverse * previous[i + 1]
                current[i][1] -= inverse * previous[i + 1][0]
                current[i][2] -= 2.0 * inverse * previous[i + 1][1]
        previous = current^
    return previous^


def _rational_basis(
    u: List[_Vector], v: List[_Vector], weights: List[Float64], p: Int, q: Int
) -> List[_Shape]:
    # Order is R, R_u, R_v, R_uu, R_vv, R_uv.
    var values: List[_Shape] = []
    var sum = _Shape(0.0)
    for j in range(q + 1):
        for i in range(p + 1):
            var n = (
                _Shape(
                    u[i][0] * v[j][0],
                    u[i][1] * v[j][0],
                    u[i][0] * v[j][1],
                    u[i][2] * v[j][0],
                    u[i][0] * v[j][2],
                    u[i][1] * v[j][1],
                    0.0,
                    0.0,
                )
                * weights[len(values)]
            )
            values.append(n)
            sum += n
    for i in range(len(values)):
        ref n = values[i]
        n[0] /= sum[0]
        n[1] = (n[1] - sum[1] * n[0]) / sum[0]
        n[2] = (n[2] - sum[2] * n[0]) / sum[0]
        n[3] = (n[3] - sum[3] * n[0] - 2.0 * sum[1] * n[1]) / sum[0]
        n[4] = (n[4] - sum[4] * n[0] - 2.0 * sum[2] * n[2]) / sum[0]
        n[5] = (n[5] - sum[5] * n[0] - sum[1] * n[2] - sum[2] * n[1]) / sum[0]
    return values^


def _rotate_modulus(layer: IGALayer) -> _Matrix3:
    var c = cos(layer.angle)
    var s = sin(layer.angle)
    var t: _Matrix3 = [
        _Vector(c * c, s * s, s * c, 0.0),
        _Vector(s * s, c * c, -s * c, 0.0),
        _Vector(-2 * s * c, 2 * s * c, c * c - s * s, 0.0),
    ]
    var rotated = _Matrix3(fill=_Vector(0.0))
    for i in range(3):
        for j in range(3):
            for r in range(3):
                for col in range(3):
                    rotated[i][j] += t[r][i] * layer.modulus[r][col] * t[col][j]
    return rotated^


def _transform_symmetric(value: _Vector, xx: Float64, xy: Float64, yy: Float64) -> _Vector:
    # The first local Cartesian axis is parallel to the first covariant axis,
    # so its product with the second contravariant basis is zero.
    return _Vector(
        xx * xx * value[0],
        xy * xy * value[0] + yy * yy * value[1] + 2.0 * xy * yy * value[2],
        2.0 * xx * xy * value[0] + 2.0 * xx * yy * value[2],
        0.0,
    )


def _geometry(
    shapes: List[_Shape], coordinates: List[_Vector]
) -> Tuple[_Vector, _Vector, _Matrix3]:
    var gu = _Vector(0.0)
    var gv = _Vector(0.0)
    var h = _Matrix3(fill=_Vector(0.0))
    for i in range(len(shapes)):
        var r = shapes[i]
        var x = coordinates[i]
        gu += r[1] * x
        gv += r[2] * x
        for j in range(3):
            h[j] += r[3 + j] * x
    return (gu, gv, h^)


def _metric(gu: _Vector, gv: _Vector) -> _Vector:
    return _Vector(_dot(gu, gu), _dot(gv, gv), _dot(gu, gv), 0.0)


def _curvature(h: _Matrix3, normal: _Vector) -> _Vector:
    return _Vector(_dot(h[0], normal), _dot(h[1], normal), _dot(h[2], normal), 0.0)


def _add_response(
    point: _QuadraturePoint,
    coordinates: List[_Vector],
    a: _Matrix3,
    b: _Matrix3,
    d: _Matrix3,
    nonlinear: Bool,
    form_tangent: Bool,
    mut force: List[Float64],
    mut stiffness: List[Float64],
):
    ref shapes = point.shapes
    var geometry = _geometry(shapes, coordinates)
    var gu = geometry[0]
    var gv = geometry[1]
    ref h = geometry[2]
    var area_vector = _cross(gu, gv)
    var area = sqrt(_dot(area_vector, area_vector))
    var normal = area_vector / area
    var membrane: List[_Vector] = []
    var bending: List[_Vector] = []
    var membrane_force: List[_Vector] = []
    var bending_force: List[_Vector] = []
    var area_derivatives: List[_Vector] = []
    var normal_derivatives: List[_Vector] = []
    var membrane_result = _Vector(0.0)
    var bending_result = _Vector(0.0)
    if nonlinear:
        var strain = _transform_symmetric(
            0.5 * (_metric(gu, gv) - point.metric), point.xx, point.xy, point.yy
        )
        var curvature = _transform_symmetric(
            point.curvature - _curvature(h, normal), point.xx, point.xy, point.yy
        )
        for j in range(3):
            membrane_result[j] = _dot(a[j], strain) + _dot(b[j], curvature)
            bending_result[j] = _dot(b[j], strain) + _dot(d[j], curvature)
    for i in range(len(shapes)):
        var r = shapes[i]
        for j in range(3):
            var unit = _Vector(0.0)
            unit[j] = 1.0
            var area_derivative = r[1] * _cross(unit, gv) + r[2] * _cross(gu, unit)
            var dn = (area_derivative - normal * _dot(normal, area_derivative)) / area
            var em = _transform_symmetric(
                _Vector(r[1] * gu[j], r[2] * gv[j], 0.5 * (r[1] * gv[j] + r[2] * gu[j]), 0.0),
                point.xx,
                point.xy,
                point.yy,
            )
            var eb = _Vector(0.0)
            for k in range(3):
                eb[k] = -(r[3 + k] * normal[j] + _dot(h[k], dn))
            eb = _transform_symmetric(eb, point.xx, point.xy, point.yy)
            if nonlinear:
                force[3 * i + j] += point.measure * (
                    _dot(membrane_result, em) + _dot(bending_result, eb)
                )
            if form_tangent:
                membrane.append(em)
                bending.append(eb)
                var fm = _Vector(0.0)
                var fb = _Vector(0.0)
                for k in range(3):
                    fm[k] = _dot(a[k], em) + _dot(b[k], eb)
                    fb[k] = _dot(b[k], em) + _dot(d[k], eb)
                membrane_force.append(fm)
                bending_force.append(fb)
                if nonlinear:
                    area_derivatives.append(area_derivative)
                    normal_derivatives.append(dn)
    var width = len(membrane)
    for i in range(width):
        for j in range(i + 1):
            var value = _dot(membrane[j], membrane_force[i]) + _dot(bending[j], bending_force[i])
            if nonlinear:
                var ri = shapes[i // 3]
                var rj = shapes[j // 3]
                var a_i = i % 3
                var a_j = j % 3
                if a_i == a_j:
                    var metric_derivative = _Vector(
                        ri[1] * rj[1],
                        ri[2] * rj[2],
                        0.5 * (ri[1] * rj[2] + ri[2] * rj[1]),
                        0.0,
                    )
                    value += _dot(
                        membrane_result,
                        _transform_symmetric(metric_derivative, point.xx, point.xy, point.yy),
                    )
                var ui = _Vector(0.0)
                var uj = _Vector(0.0)
                ui[a_i] = 1.0
                uj[a_j] = 1.0
                var d2a = (ri[1] * rj[2] - ri[2] * rj[1]) * _cross(ui, uj)
                var ni = normal_derivatives[i]
                var nj = normal_derivatives[j]
                var ai = _dot(normal, area_derivatives[i])
                var aj = _dot(normal, area_derivatives[j])
                var d2n = (
                    d2a
                    - ni * aj
                    - nj * ai
                    - normal * (_dot(ni, area_derivatives[j]) + _dot(normal, d2a))
                ) / area
                var curvature_derivative = _Vector(0.0)
                for k in range(3):
                    curvature_derivative[k] = -(
                        ri[3 + k] * nj[a_i] + rj[3 + k] * ni[a_j] + _dot(h[k], d2n)
                    )
                value += _dot(
                    bending_result,
                    _transform_symmetric(curvature_derivative, point.xx, point.xy, point.yy),
                )
            value *= point.measure
            stiffness[i * width + j] += value
            if i != j:
                stiffness[j * width + i] += value


def prepare_iga_shell(
    u_knots: List[Float64],
    v_knots: List[Float64],
    u_span: Int,
    v_span: Int,
    p: Int,
    q: Int,
    coords: List[_Vector],
    weights: List[Float64],
    layers: List[IGALayer],
    gravity: _Vector,
    nonlinear_geometry: Bool,
) raises -> IGAShellInput:
    var height = 0.0
    for layer in layers:
        height += layer.thickness
    var z = -0.5 * height
    var density = 0.0
    var a = _Matrix3(fill=_Vector(0.0))
    var b = _Matrix3(fill=_Vector(0.0))
    var d = _Matrix3(fill=_Vector(0.0))
    for layer in layers:
        var t = layer.thickness
        var center = z + 0.5 * t
        var modulus = _rotate_modulus(layer)
        for i in range(3):
            a[i] += t * modulus[i]
            b[i] += t * center * modulus[i]
            d[i] += (t * center * center + t * t * t / 12.0) * modulus[i]
        z += t
        density += t * layer.density
    var us: List[Float64] = []
    var vs: List[Float64] = []
    var wu: List[Float64] = []
    var wv: List[Float64] = []
    beam_integration_rule("Legendre", p + 1, us, wu)
    beam_integration_rule("Legendre", q + 1, vs, wv)
    var du = u_knots[u_span + 1] - u_knots[u_span]
    var dv = v_knots[v_span + 1] - v_knots[v_span]
    var points: List[_QuadraturePoint] = []
    for i in range(len(us)):
        var u = _basis(u_knots, u_span, p, u_knots[u_span] + du * us[i])
        for j in range(len(vs)):
            var v = _basis(v_knots, v_span, q, v_knots[v_span] + dv * vs[j])
            var shapes = _rational_basis(u, v, weights, p, q)
            var geometry = _geometry(shapes, coords)
            var gu = geometry[0]
            var gv = geometry[1]
            var area_vector = _cross(gu, gv)
            var area = sqrt(_dot(area_vector, area_vector))
            if not (area > 0.0):
                raise Error("IGA KLShell surface has a singular mapping")
            var length = sqrt(_dot(gu, gu))
            var xx = 1.0 / length
            var yy = length / area
            var xy = -_dot(gu, gv) * xx / area
            var metric = _metric(gu, gv)
            var curvature = _curvature(geometry[2], area_vector / area)
            points.append(
                _QuadraturePoint(
                    shapes^, xx, xy, yy, area * du * dv * wu[i] * wv[j], metric, curvature
                )
            )
    return IGAShellInput(coords.copy(), points^, a^, b^, d^, density, gravity, nonlinear_geometry)
