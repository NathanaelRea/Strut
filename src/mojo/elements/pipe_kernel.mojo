from std.math import asin, cos, sin, sqrt

comptime PipeVector = SIMD[DType.float64, 4]
comptime PipeBasicVector = SIMD[DType.float64, 8]
comptime PipeMatrix = Array[Float64, 36]


@fieldwise_init
struct PipeSectionData(ImplicitlyCopyable):
    var diameter: Float64
    var wall: Float64
    var shear_factor: Float64
    var density: Float64


@fieldwise_init
struct PipeGeometry(ImplicitlyCopyable):
    var x: PipeVector
    var y: PipeVector
    var z: PipeVector
    var length: Float64
    var radius: Float64
    var half_angle: Float64


def pipe_cross(a: PipeVector, b: PipeVector) -> PipeVector:
    return PipeVector(
        a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0], 0
    )


def pipe_dot(a: PipeVector, b: PipeVector) -> Float64:
    return (a * b).reduce_add()


def pipe_norm(a: PipeVector) -> Float64:
    return sqrt(pipe_dot(a, a))


def pipe_geometry(
    i: PipeVector,
    j: PipeVector,
    center: PipeVector,
    curved: Bool,
    intersection: Bool,
    tol_wall: Float64,
    wall: Float64,
) raises -> PipeGeometry:
    var chord = j - i
    var length = pipe_norm(chord)
    if length < 1e-16:
        raise Error("pipe chord is too short")
    var x = chord / length
    var global_z = PipeVector(0, 0, 1, 0)
    var y = pipe_cross(global_z, x)
    if pipe_norm(y) == 0.0:
        y = pipe_cross(PipeVector(1, 0, 0, 0), x)
    var radius = 0.0
    var half_angle = 0.0
    if curved:
        var c = center
        if intersection:
            var it = c - i
            var jt = c - j
            var normal = pipe_cross(it, jt)
            if pipe_norm(normal) == 0.0:
                raise Error("pipe tangent intersection is collinear")
            normal /= pipe_norm(normal)
            var determinant = pipe_dot(it, pipe_cross(jt, normal))
            c = (
                pipe_dot(it, i) * pipe_cross(jt, normal)
                + pipe_dot(jt, j) * pipe_cross(normal, it)
                + pipe_dot(normal, c) * pipe_cross(it, jt)
            ) / determinant
        y = c - (i + j) * 0.5
        var ri = pipe_norm(c - i)
        var rj = pipe_norm(c - j)
        radius = (ri + rj) * 0.5
        if radius <= 0.0 or abs(ri - rj) > tol_wall * wall or length * 0.5 > 0.9848 * radius:
            raise Error("invalid curved pipe radius")
        half_angle = asin(length * 0.5 / radius)
    y /= pipe_norm(y)
    return PipeGeometry(x, y, pipe_cross(x, y), length, radius, half_angle)


def pipe_flexibility(theta: Float64, geometry: PipeGeometry) -> PipeMatrix:
    var c = cos(theta)
    var s = sin(theta)
    var angle = geometry.half_angle
    var radius = geometry.radius
    var inv_l = 1.0 / geometry.length
    var h0 = radius * cos(angle)
    var mat = PipeMatrix(fill=0)
    mat[0] = c
    mat[1] = -s * inv_l
    mat[2] = mat[1]
    mat[6] = h0 - radius * c
    mat[7] = radius * s * inv_l - 0.5
    mat[8] = radius * s * inv_l + 0.5
    mat[15] = s * h0 * inv_l - 0.5 * c
    mat[16] = s * h0 * inv_l + 0.5 * c
    mat[17] = -s
    mat[21] = radius * inv_l * (1 - cos(theta - angle))
    mat[22] = radius * inv_l * (1 - cos(theta + angle))
    mat[23] = c
    mat[24] = s
    mat[25] = c * inv_l
    mat[26] = mat[25]
    mat[33] = inv_l
    mat[34] = inv_l
    return mat^


def _pipe_inverse(mut matrix: PipeMatrix) raises -> PipeMatrix:
    var result = PipeMatrix(fill=0)
    for a in range(6):
        result[7 * a] = 1
    for a in range(6):
        var pivot = a
        for row in range(a + 1, 6):
            if abs(matrix[row * 6 + a]) > abs(matrix[pivot * 6 + a]):
                pivot = row
        if matrix[pivot * 6 + a] == 0:
            raise Error("singular pipe flexibility")
        if pivot != a:
            for col in range(6):
                var temp = matrix[pivot * 6 + col]
                matrix[pivot * 6 + col] = matrix[a * 6 + col]
                matrix[a * 6 + col] = temp
                temp = result[pivot * 6 + col]
                result[pivot * 6 + col] = result[a * 6 + col]
                result[a * 6 + col] = temp
        var diagonal = matrix[a * 7]
        for col in range(6):
            matrix[a * 6 + col] /= diagonal
            result[a * 6 + col] /= diagonal
        for row in range(6):
            if row == a:
                continue
            var factor = matrix[row * 6 + a]
            for col in range(6):
                matrix[row * 6 + col] -= factor * matrix[a * 6 + col]
                result[row * 6 + col] -= factor * result[a * 6 + col]
    return result^


def pipe_basic(
    geometry: PipeGeometry,
    section: PipeSectionData,
    material: PipeVector,
    dt: Float64,
    pressure: Float64,
    thermal_load: Bool,
    pressure_load: Bool,
    fixed_curve_factor: Float64 = 0.0,
) raises -> Tuple[PipeMatrix, PipeBasicVector, PipeBasicVector, Float64]:
    var ro = section.diameter * 0.5
    var ri = ro - section.wall
    var ro2 = ro * ro
    var ri2 = ri * ri
    var area = 3.141592653589793 * (ro2 - ri2)
    var inertia = 0.25 * 3.141592653589793 * (ro2 * ro2 - ri2 * ri2)
    if area <= 0 or inertia <= 0:
        raise Error("invalid pipe wall thickness")
    var shear_factor = section.shear_factor
    if shear_factor <= 0:
        var denominator = (ro2 + ri2) * section.wall
        shear_factor = (4 * (ro2 * ro - ri2 * ri) / 3) / denominator if denominator >= 1e-8 else 100
    var e = material[0]
    var nu = material[1]
    var alpha = material[2]
    var g = e / (2 * (1 + nu))
    var l = geometry.length
    var kb = PipeMatrix(fill=0)
    var free = PipeBasicVector(0)
    if thermal_load and dt > 0:
        free[0] = alpha * dt * l
    var pressure_axial = (
        0.25 * pressure * (section.diameter - section.wall) * (1 - 2 * nu) * l / (e * section.wall)
    )
    if pressure_load:
        free[0] += pressure_axial
    if geometry.radius == 0:
        kb[0] = e * area / l
        kb[35] = 2 * g * inertia / l
        var shear = e * inertia * shear_factor / (g * area * l * l)
        var a = 1 + 3 * shear
        var b = 1 - 6 * shear
        var denominator = 4 * a * a - b * b
        for first in [1, 3]:
            kb[first * 7] = (3 * a / denominator) * 4 * e * inertia / l
            kb[(first + 1) * 7] = kb[first * 7]
            kb[first * 7 + 1] = (3 * b / denominator) * 2 * e * inertia / l
            kb[first * 7 + 6] = kb[first * 7 + 1]
        return (kb^, free, PipeBasicVector(0), 1.0)
    var radius = geometry.radius
    var angle = geometry.half_angle
    var rm = (section.diameter - section.wall) * 0.5
    var h = section.wall * radius / (rm * rm)
    var kp = max(
        1.0, 1.65 / h / (1 + 6 * pressure / (e * h) * (radius / section.wall) ** (4.0 / 3.0))
    )
    if fixed_curve_factor > 0.0:
        kp = fixed_curve_factor
    var shear_flexibility = shear_factor / (g * area) if shear_factor <= 99 else 0.0
    var fs = PipeBasicVector(
        1 / (e * area),
        kp / (e * inertia),
        kp / (e * inertia),
        1 / (2 * g * inertia),
        shear_flexibility,
        shear_flexibility,
        0,
        0,
    )
    var weights = _pipe_weights()
    var points = _pipe_points()
    var flexibility = PipeMatrix(fill=0)
    for p in range(10):
        for sign in [-1.0, 1.0]:
            var bx = pipe_flexibility(sign * points[p] * angle, geometry)
            for row in range(6):
                for col in range(6):
                    var value = 0.0
                    for k in range(6):
                        value += bx[k * 6 + row] * fs[k] * bx[k * 6 + col]
                    flexibility[row * 6 + col] += weights[p] * angle * value
    for i in range(36):
        flexibility[i] *= radius
    if pressure_load and pressure != 0:
        var curvature = -3.14159265 * rm**4 * pressure * 0.5 / (e * inertia)
        curvature *= (2 - 2 * nu + (3 + 1.5 * nu) * (rm / radius) ** 2) / radius
        free[0] += 2 * radius * radius * curvature * (angle * cos(angle) - sin(angle))
        free[1] -= radius * curvature * angle
        free[2] += radius * curvature * angle
    return (_pipe_inverse(flexibility), free, fs, kp)


def pipe_basic_transform(geometry: PipeGeometry) -> Array[Float64, 72]:
    var result = Array[Float64, 72](fill=0)
    for c in range(3):
        result[c] = -geometry.x[c]
        result[6 + c] = geometry.x[c]
        result[5 * 12 + 3 + c] = -geometry.x[c]
        result[5 * 12 + 9 + c] = geometry.x[c]
        for end in range(2):
            var rz = (1 + end) * 12
            var ry = (3 + end) * 12
            result[rz + c] = geometry.y[c] / geometry.length
            result[rz + 6 + c] = -result[rz + c]
            result[rz + 3 + 6 * end + c] = geometry.z[c]
            result[ry + c] = -geometry.z[c] / geometry.length
            result[ry + 6 + c] = -result[ry + c]
            result[ry + 3 + 6 * end + c] = geometry.y[c]
    return result^


@fieldwise_init
struct PipeElementData(Copyable, Movable):
    var geometry: PipeGeometry
    var tangent: PipeMatrix
    var expansion: PipeBasicVector
    var section_flexibility: PipeBasicVector


def pipe_update(
    pipe: PipeElementData,
    displacement: List[Float64],
    mut tangent: List[List[Float64]],
    mut force: List[Float64],
):
    var transform = pipe_basic_transform(pipe.geometry)
    var basic = -pipe.expansion
    for i in range(6):
        for j in range(12):
            basic[i] += transform[12 * i + j] * displacement[j]
    var product = Array[Float64, 72](fill=0)
    for i in range(6):
        for j in range(12):
            for k in range(6):
                product[12 * i + j] += pipe.tangent[6 * i + k] * transform[12 * k + j]
    tangent.resize(12, List[Float64]())
    force.resize(12, 0.0)
    for i in range(12):
        tangent[i].resize(12, 0.0)
        force[i] = 0.0
        for k in range(6):
            force[i] += product[12 * k + i] * basic[k]
        for j in range(12):
            var value = 0.0
            for k in range(6):
                value += transform[12 * k + i] * product[12 * k + j]
            tangent[i][j] = value


def pipe_basic_force(pipe: PipeElementData, displacement: List[Float64]) -> List[Float64]:
    var transform = pipe_basic_transform(pipe.geometry)
    var basic = -pipe.expansion
    for i in range(6):
        for j in range(12):
            basic[i] += transform[12 * i + j] * displacement[j]
    var force = List[Float64](length=6, fill=0)
    for i in range(6):
        for j in range(6):
            force[i] += pipe.tangent[6 * i + j] * basic[j]
    return force^


def pipe_local_force(geometry: PipeGeometry, global_force: List[Float64]) -> List[Float64]:
    var local = List[Float64]()
    for block in range(4):
        var first = 3 * block
        var force = PipeVector(
            global_force[first], global_force[first + 1], global_force[first + 2], 0
        )
        local.append(pipe_dot(geometry.x, force))
        local.append(pipe_dot(geometry.y, force))
        local.append(pipe_dot(geometry.z, force))
    return local^


def pipe_uniform_load(
    pipe: PipeElementData,
    global_load: PipeVector,
    mut force: List[Float64],
) -> PipeBasicVector:
    var geometry = pipe.geometry
    var x = pipe_dot(geometry.x, global_load)
    var y = pipe_dot(geometry.y, global_load)
    var z = pipe_dot(geometry.z, global_load)
    var l = geometry.length
    var r = geometry.radius
    var theta0 = geometry.half_angle
    var local = Array[Float64, 12](fill=0)
    var basic = PipeBasicVector(0)
    if r == 0.0:
        local[0] = -x * l
        local[1] = -0.5 * y * l
        local[7] = local[1]
        local[2] = -0.5 * z * l
        local[8] = local[2]
        basic[0] = -0.5 * x * l
        basic[1] = -y * l * l / 12
        basic[2] = -basic[1]
        basic[3] = z * l * l / 12
        basic[4] = -basic[3]
    else:
        var h0 = r * cos(theta0)
        local[0] = -2 * x * r * theta0
        var opposite = x * r * (1 - 2 * theta0 * h0 / l)
        local[1] = opposite - y * r * theta0
        local[7] = -opposite - y * r * theta0
        local[2] = -z * r * theta0
        local[8] = local[2]
        local[3] = z * r * (l - 2 * theta0 * h0)
        var free = PipeBasicVector(0)
        var points = _pipe_points()
        var weights = _pipe_weights()
        for p in range(10):
            for sign in [-1.0, 1.0]:
                var theta = sign * points[p] * theta0
                var bx = pipe_flexibility(theta, geometry)
                var weight = weights[p] * theta0 * r
                var c = cos(theta)
                var s = sin(theta)
                var ct = cos(theta - theta0)
                var st = sin(theta - theta0)
                var sp = PipeBasicVector(0)
                sp[0] = (
                    x * r * (c * theta0 - s - c * theta + 2 * s * theta0 * h0 / l)
                    - y * r * s * theta
                )
                sp[1] = x * r * (
                    c * r * theta - 2 * s * r * theta0 * h0 / l - c * r * theta0 + theta0 * h0
                ) + y * r * (s * r * theta - theta0 * l * 0.5 + c * r - h0)
                sp[2] = z * r * r * (-theta0 * st + ct - 1)
                sp[3] = z * r * r * (-theta + theta0 * ct + st)
                sp[4] = (
                    x * r * (c + s * theta0 - s * theta - 2 * c * theta0 * h0 / l)
                    + y * r * c * theta
                )
                sp[5] = -z * r * theta
                for a in range(6):
                    for b in range(6):
                        free[a] += weight * bx[6 * b + a] * pipe.section_flexibility[b] * sp[b]
        for a in range(6):
            for b in range(6):
                basic[a] -= pipe.tangent[6 * a + b] * free[b]
    var transform = pipe_basic_transform(geometry)
    for i in range(12):
        var block = i // 3 * 3
        var c = i % 3
        force[i] += (
            local[block] * geometry.x[c]
            + local[block + 1] * geometry.y[c]
            + local[block + 2] * geometry.z[c]
        )
        for a in range(6):
            force[i] += transform[12 * a + i] * basic[a]
    return basic


def _pipe_weights() -> List[Float64]:
    return [
        0.1527533871307258,
        0.1491729864726037,
        0.1420961093183820,
        0.1316886384491766,
        0.1181945319615184,
        0.1019301198172404,
        0.0832767415767048,
        0.0626720483341091,
        0.0406014298003869,
        0.0176140071391521,
    ]


def _pipe_points() -> List[Float64]:
    return [
        0.0765265211334973,
        0.2277858511416451,
        0.3737060887154195,
        0.5108670019508271,
        0.6360536807265150,
        0.7463319064601508,
        0.8391169718222188,
        0.9122344282513259,
        0.9639719272779138,
        0.9931285991850949,
    ]


@fieldwise_init
struct PipeOptions(ImplicitlyCopyable):
    var material: Int
    var section: Int
    var reference_temperature: Float64
    var pressure: Float64
    var thermal_load: Bool
    var pressure_load: Bool
    var curve_factor: Float64
