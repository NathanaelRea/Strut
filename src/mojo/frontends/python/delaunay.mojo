from std.math import sqrt

comptime Point = SIMD[DType.float64, 4]
comptime Triangle = SIMD[DType.int64, 4]


def _area(a: Point, b: Point, c: Point) -> Float64:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _inside_circle(a: Point, b: Point, c: Point, p: Point) -> Bool:
    var x = a - p
    var y = b - p
    var z = c - p
    var determinant = (
        (x * x).reduce_add() * (y[0] * z[1] - y[1] * z[0])
        - (y * y).reduce_add() * (x[0] * z[1] - x[1] * z[0])
        + (z * z).reduce_add() * (x[0] * y[1] - x[1] * y[0])
    )
    return determinant >= 0.0


def alpha_triangles(input: List[Point], alpha: Float64) raises -> List[Triangle]:
    var count = len(input)
    var result: List[Triangle] = []
    if count < 3:
        return result^
    var low = input[0]
    var high = input[0]
    for point in input:
        for axis in range(2):
            low[axis] = min(low[axis], point[axis])
            high[axis] = max(high[axis], point[axis])
    var width = max(high[0] - low[0], high[1] - low[1])
    if width == 0.0:
        return result^
    var points: List[Point] = []
    for point in input:
        points.append((point - low) / width)
    points.extend(
        [Point(-32.0, -32.0, 0.0, 0.0), Point(33.0, -32.0, 0.0, 0.0), Point(0.5, 33.0, 0.0, 0.0)]
    )
    var triangles: List[Triangle] = [
        Triangle(Int64(count), Int64(count + 1), Int64(count + 2), Int64(0))
    ]
    for index in range(count):
        var point = points[index]
        var repeated = False
        for j in range(index):
            if point[0] == points[j][0] and point[1] == points[j][1]:
                repeated = True
                break
        if repeated:
            continue
        var edges: Dict[Tuple[Int, Int], Tuple[Int, Int]] = {}
        var retained: List[Triangle] = []
        for triangle in triangles:
            if not _inside_circle(
                points[Int(triangle[0])], points[Int(triangle[1])], points[Int(triangle[2])], point
            ):
                retained.append(triangle)
                continue
            for side in range(3):
                var a = Int(triangle[side])
                var b = Int(triangle[(side + 1) % 3])
                var key = (min(a, b), max(a, b))
                if key in edges:
                    _ = edges.pop(key)
                else:
                    edges[key] = (a, b)
        for key in edges.keys():
            var (a, b) = edges[key]
            var area = _area(points[a], points[b], point)
            if area > 0.0:
                retained.append(Triangle(Int64(a), Int64(b), Int64(index), Int64(0)))
            elif area < 0.0:
                retained.append(Triangle(Int64(b), Int64(a), Int64(index), Int64(0)))
        triangles = retained^
    var minimum_edge_sum = 0.0
    var radii: List[Float64] = []
    for triangle in triangles:
        if (
            triangle[0] >= Int64(count)
            or triangle[1] >= Int64(count)
            or triangle[2] >= Int64(count)
        ):
            continue
        var a = points[Int(triangle[0])]
        var b = points[Int(triangle[1])]
        var c = points[Int(triangle[2])]
        var ab = a - b
        var bc = b - c
        var ca = c - a
        var ab2 = (ab * ab).reduce_add()
        var bc2 = (bc * bc).reduce_add()
        var ca2 = (ca * ca).reduce_add()
        minimum_edge_sum += sqrt(min(ab2, min(bc2, ca2)))
        radii.append(sqrt(ab2 * bc2 * ca2) / (2.0 * _area(a, b, c)))
        result.append(triangle)
    if alpha < 0.0 or len(result) == 0:
        return result^
    var average = minimum_edge_sum / Float64(len(result))
    var accepted: List[Triangle] = []
    for i in range(len(result)):
        if radii[i] / average <= alpha:
            accepted.append(result[i])
    return accepted^
