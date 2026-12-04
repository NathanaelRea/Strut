from std.collections import Set
from std.math import sqrt

comptime Point3 = SIMD[DType.float64, 4]
comptime Tetrahedron = SIMD[DType.int64, 4]
comptime Face = Tuple[Int, Int, Int]


def cross3(a: Point3, b: Point3) -> Point3:
    return Point3(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def six_volume(a: Point3, b: Point3, c: Point3, d: Point3) -> Float64:
    return ((b - a) * cross3(c - a, d - a)).reduce_add()


def face_key(a: Int, b: Int, c: Int) -> Face:
    var first = min(a, min(b, c))
    var last = max(a, max(b, c))
    return (first, a + b + c - first - last, last)


def _circumsphere(points: List[Point3], cell: Tetrahedron) raises -> Tuple[Point3, Float64]:
    var center = points[Int(cell[0])]
    var u = points[Int(cell[1])] - center
    var v = points[Int(cell[2])] - center
    var w = points[Int(cell[3])] - center
    var vw = cross3(v, w)
    var wu = cross3(w, u)
    var uv = cross3(u, v)
    var relative = (
        (u * u).reduce_add() * vw + (v * v).reduce_add() * wu + (w * w).reduce_add() * uv
    ) / (2.0 * (u * vw).reduce_add())
    return (center + relative, (relative * relative).reduce_add())


def _shortest_edge_squared(points: List[Point3], cell: Tetrahedron) raises -> Float64:
    var shortest2 = Float64.MAX_FINITE
    for j in range(4):
        for k in range(j + 1, 4):
            var edge = points[Int(cell[j])] - points[Int(cell[k])]
            shortest2 = min(shortest2, (edge * edge).reduce_add())
    return shortest2


def radius_edge_ratio(points: List[Point3], cell: Tetrahedron) raises -> Float64:
    var (_, squared_radius) = _circumsphere(points, cell)
    return sqrt(squared_radius / _shortest_edge_squared(points, cell))


def _oriented_cell(points: List[Point3], a: Int, b: Int, c: Int, d: Int) raises -> Tetrahedron:
    var volume = six_volume(points[a], points[b], points[c], points[d])
    if abs(volume) <= 1e-14:
        return Tetrahedron(-1)
    if volume > 0.0:
        return Tetrahedron(Int64(a), Int64(b), Int64(c), Int64(d))
    return Tetrahedron(Int64(b), Int64(a), Int64(c), Int64(d))


def alpha_tetrahedra(input: List[Point3], alpha: Float64) raises -> List[Tetrahedron]:
    var count = len(input)
    var result: List[Tetrahedron] = []
    if count < 4:
        return result^
    var low = input[0]
    var high = input[0]
    for point in input:
        for axis in range(3):
            low[axis] = min(low[axis], point[axis])
            high[axis] = max(high[axis], point[axis])
    var extent = high - low
    var scale = max(extent[0], max(extent[1], extent[2]))
    if scale == 0.0:
        return result^
    var points: List[Point3] = []
    for point in input:
        points.append((point - low) / scale)
    points.extend(
        [
            Point3(64.0, 64.0, 64.0, 0.0),
            Point3(-64.0, -64.0, 64.0, 0.0),
            Point3(-64.0, 64.0, -64.0, 0.0),
            Point3(64.0, -64.0, -64.0, 0.0),
        ]
    )
    var cells: List[Tetrahedron] = [_oriented_cell(points, count, count + 1, count + 2, count + 3)]
    for i in range(count):
        var repeated = False
        for j in range(i):
            if points[i] == points[j]:
                repeated = True
                break
        if repeated:
            continue
        var boundary = Set[Face]()
        var retained: List[Tetrahedron] = []
        for cell in cells:
            var (center, squared_radius) = _circumsphere(points, cell)
            var offset = points[i] - center
            if (offset * offset).reduce_add() > squared_radius:
                retained.append(cell)
                continue
            for side in range(4):
                var key = face_key(
                    Int(cell[(side + 1) % 4]), Int(cell[(side + 2) % 4]), Int(cell[(side + 3) % 4])
                )
                if key in boundary:
                    boundary.remove(key)
                else:
                    boundary.add(key)
        for key in boundary:
            var (a, b, c) = key
            var cell = _oriented_cell(points, a, b, c, i)
            if cell[0] >= 0:
                retained.append(cell)
        cells = retained^
    var sum = 0.0
    var radii: List[Float64] = []
    for cell in cells:
        if max(max(cell[0], cell[1]), max(cell[2], cell[3])) >= Int64(count):
            continue
        result.append(cell)
        if alpha < 0.0:
            continue
        sum += sqrt(_shortest_edge_squared(points, cell))
        var (_, squared_radius) = _circumsphere(points, cell)
        radii.append(sqrt(squared_radius))
    if alpha < 0.0 or len(result) == 0:
        return result^
    var limit = alpha * sum / Float64(len(result))
    var accepted: List[Tetrahedron] = []
    for i in range(len(result)):
        if radii[i] <= limit:
            accepted.append(result[i])
    return accepted^
