"""Four-node wall projection and elastic plate response of OpenSees MVLEM_3D."""

from std.collections import Array, List
from std.math import sqrt
from std.os import abort
from elements.mvlem import MVLEMGeometry, mvlem_response
from materials import UniMaterialDef, UniMaterialState


comptime WallPoint = SIMD[DType.float64, 4]
comptime WALL3D_DOFS = 24
comptime WallCornerPoints = Array[WallPoint, 4]
comptime _WallVector = Array[Float64, WALL3D_DOFS]
comptime _WallMatrix = Array[Float64, WALL3D_DOFS * WALL3D_DOFS]
comptime _WallProjection = Array[Float64, 6 * WALL3D_DOFS]
comptime _PlateDOFs: Array[Int, 12] = [2, 3, 4, 8, 9, 10, 14, 15, 16, 20, 21, 22]
comptime _PlateEntries: Array[Int, 144] = [
    1,
    -2,
    3,
    4,
    5,
    6,
    7,
    -8,
    -9,
    10,
    -11,
    12,
    -2,
    13,
    14,
    5,
    15,
    0,
    8,
    16,
    0,
    11,
    17,
    0,
    3,
    14,
    18,
    -6,
    0,
    19,
    -9,
    0,
    20,
    -12,
    0,
    21,
    4,
    5,
    -6,
    1,
    -2,
    -3,
    10,
    -11,
    -12,
    7,
    -8,
    9,
    5,
    15,
    0,
    -2,
    13,
    -14,
    11,
    17,
    0,
    8,
    16,
    0,
    6,
    0,
    19,
    -3,
    -14,
    18,
    12,
    0,
    21,
    9,
    0,
    20,
    7,
    8,
    -9,
    10,
    11,
    12,
    1,
    2,
    3,
    4,
    -5,
    6,
    -8,
    16,
    0,
    -11,
    17,
    0,
    2,
    13,
    -14,
    -5,
    15,
    0,
    -9,
    0,
    20,
    -12,
    0,
    21,
    3,
    -14,
    18,
    -6,
    0,
    19,
    10,
    11,
    -12,
    7,
    8,
    9,
    4,
    -5,
    -6,
    1,
    2,
    -3,
    -11,
    17,
    0,
    -8,
    16,
    0,
    -5,
    15,
    0,
    2,
    13,
    14,
    12,
    0,
    21,
    9,
    0,
    20,
    6,
    0,
    19,
    -3,
    14,
    18,
]


def _dot(a: WallPoint, b: WallPoint) -> Float64:
    return (a * b).reduce_add()


def _length(a: WallPoint) -> Float64:
    return sqrt(_dot(a, a))


def _cross(a: WallPoint, b: WallPoint) -> WallPoint:
    return WallPoint(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def prepare_wall3d_height(xyz: WallCornerPoints) -> Float64:
    var left = _length(xyz[2] - xyz[0])
    var right = _length(xyz[3] - xyz[1])
    if left == 0.0 or right == 0.0 or left / right < 0.99 or left / right > 1.01:
        abort("three-dimensional MVLEM wall requires equal positive side heights")
    return 0.5 * (left + right)


def _elastic_local(
    width: Float64,
    height: Float64,
    thickness: Float64,
    modulus: Float64,
    poisson: Float64,
    thickness_modifier: Float64,
) -> _WallMatrix:
    var w2 = width * width
    var h2 = height * height
    var w3 = w2 * width
    var h3 = h2 * height
    var w4 = w2 * w2
    var h4 = h2 * h2
    var nh = poisson * h2
    var nw = poisson * w2
    var plate_t = thickness * thickness_modifier
    var f = modulus * plate_t * plate_t * plate_t / (poisson * poisson - 1.0)
    var k = Array[Float64, 22](fill=0.0)
    k[1] = -f * (10.0 * h4 + 10.0 * w4 + 7.0 * h2 * w2 - 2.0 * nh * w2) / (30.0 * h3 * w3)
    k[2] = f * (4.0 * nh + h2 + 10.0 * w2) / (60.0 * h2 * width)
    k[3] = f * (4.0 * nw + 10.0 * h2 + w2) / (60.0 * height * w2)
    k[4] = f * (10.0 * h4 - 5.0 * w4 + 7.0 * h2 * w2 - 2.0 * nh * w2) / (30.0 * h3 * w3)
    k[5] = f * (4.0 * nh + h2 - 5.0 * w2) / (60.0 * h2 * width)
    k[6] = f * (10.0 * h2 - nw + w2) / (60.0 * height * w2)
    k[7] = -f * (5.0 * h4 - 10.0 * w4 - 7.0 * h2 * w2 + 2.0 * nh * w2) / (30.0 * h3 * w3)
    k[8] = f * (h2 - nh + 10.0 * w2) / (60.0 * h2 * width)
    k[9] = f * (4.0 * nw - 5.0 * h2 + w2) / (60.0 * height * w2)
    k[10] = f * (5.0 * h4 + 5.0 * w4 - 7.0 * h2 * w2 + 2.0 * nh * w2) / (30.0 * h3 * w3)
    k[11] = f * (nh - h2 + 5.0 * w2) / (60.0 * h2 * width)
    k[12] = f * (nw + 5.0 * h2 - w2) / (60.0 * height * w2)
    k[13] = -f * (h2 - nh + 5.0 * w2) / (45.0 * height * width)
    k[14] = f * poisson / 12.0
    k[15] = -f * (2.0 * nh - 2.0 * h2 + 5.0 * w2) / (90.0 * height * width)
    k[16] = -f * (nh - h2 + 10.0 * w2) / (180.0 * height * width)
    k[17] = -f * (h2 - nh + 5.0 * w2) / (180.0 * height * width)
    k[18] = f * width * (poisson - 1.0) / (45.0 * height) - f * height / (9.0 * width)
    k[19] = -f * height / (18.0 * width) - f * width * (poisson - 1.0) / (180.0 * height)
    k[20] = -f * height / (18.0 * width) - f * width * (2.0 * poisson - 2.0) / (90.0 * height)
    k[21] = f * width * (poisson - 1.0) / (180.0 * height) - f * height / (36.0 * width)
    var result = _WallMatrix(fill=0.0)
    for i in range(12):
        var row = materialize[_PlateDOFs]()[i]
        for j in range(12):
            var col = materialize[_PlateDOFs]()[j]
            var term = materialize[_PlateEntries]()[12 * i + j]
            result[WALL3D_DOFS * row + col] = -k[-term] if term < 0 else k[term]

    # Elastic connecting beams join each pair of nodes across the wall width.
    var axial = modulus * thickness * height / width
    var ei = modulus * 0.5 * thickness * h3 / 12.0
    var v = 12.0 * ei / w3
    var m = 6.0 * ei / w2
    var t = 2.0 * ei / width
    var bending: Array[Float64, 16] = [v, m, -v, m, m, 2 * t, -m, t, -v, -m, v, -m, m, t, -m, 2 * t]
    var dofs: Array[Int, 4] = [1, 5, 7, 11]
    for base in [0, 12]:
        result[WALL3D_DOFS * base + base] = axial
        result[WALL3D_DOFS * base + base + 6] = -axial
        result[WALL3D_DOFS * (base + 6) + base] = -axial
        result[WALL3D_DOFS * (base + 6) + base + 6] = axial
        for i in range(4):
            for j in range(4):
                result[WALL3D_DOFS * (base + dofs[i]) + base + dofs[j]] = bending[4 * i + j]
    return result^


struct MVLEM3DGeometry(Copyable, Movable):
    var axes: Array[WallPoint, 3]
    var projection: _WallProjection
    var elastic: _WallMatrix
    var density: Float64
    var node_mass: Float64
    var use_horizontal_ratio: Bool

    def __init__(
        out self,
        points: WallCornerPoints,
        wall: MVLEMGeometry,
        modulus: Float64,
        poisson: Float64,
        thickness_modifier: Float64,
        density: Float64,
        compare_edge_lengths: Bool = True,
        use_horizontal_ratio: Bool = True,
    ):
        self.use_horizontal_ratio = use_horizontal_ratio
        var width = 0.0
        var area = 0.0
        for fiber in wall.fibers:
            width += fiber.width
            area += fiber.concrete_area + fiber.steel_area
        var x = points[1] - points[0]
        var y = points[2] - points[0]
        var bottom = _length(x)
        var top = _length(points[3] - points[2])
        if (
            bottom == 0.0
            or top == 0.0
            or (compare_edge_lengths and (bottom / top < 0.99 or bottom / top > 1.01))
            or width / bottom < 0.99
            or width / bottom > 1.01
            or width / top < 0.99
            or width / top > 1.01
        ):
            abort("three-dimensional MVLEM wall width must match the fiber widths")
        x /= bottom
        y /= _length(y)
        self.axes = [x, y, _cross(x, y)]
        self.density = density
        self.node_mass = density * area * wall.height / 4.0
        var local = _elastic_local(
            width, wall.height, area / width, modulus, poisson, thickness_modifier
        )
        self.elastic = _WallMatrix(fill=0.0)
        for i in range(WALL3D_DOFS):
            for j in range(WALL3D_DOFS):
                for a in range(3):
                    for b in range(3):
                        self.elastic[WALL3D_DOFS * i + j] += (
                            self.axes[a][i % 3]
                            * local[WALL3D_DOFS * (3 * (i // 3) + a) + 3 * (j // 3) + b]
                            * self.axes[b][j % 3]
                        )
        self.projection = _WallProjection(fill=0.0)
        var d = width / 2.0
        var rotation = 1.0 / (2.0 * d * d + 2.0)
        for node in range(4):
            var end = 3 * (node // 2)
            var p = WALL3D_DOFS * end + 6 * node
            var translation = -rotation * d if node % 2 == 0 else rotation * d
            for a in range(3):
                self.projection[p + a] = 0.5 * self.axes[0][a]
                self.projection[p + WALL3D_DOFS + a] = 0.5 * self.axes[1][a]
                self.projection[p + 2 * WALL3D_DOFS + a] = translation * self.axes[1][a]
                self.projection[p + 2 * WALL3D_DOFS + a + 3] = rotation * self.axes[2][a]

    def __init__(out self, *, copy: Self):
        self.axes = copy.axes.copy()
        self.projection = copy.projection.copy()
        self.elastic = copy.elastic.copy()
        self.density = copy.density
        self.node_mass = copy.node_mass
        self.use_horizontal_ratio = copy.use_horizontal_ratio

    def wall_displacement(self, u: List[Float64]) -> Array[Float64, 6]:
        var local = Array[Float64, 6](fill=0.0)
        for a in range(6):
            for i in range(WALL3D_DOFS):
                local[a] += self.projection[WALL3D_DOFS * a + i] * u[i]
        return local^

    def mass_metric(self) -> Array[Float64, 9]:
        var result = Array[Float64, 9](fill=0.0)
        for i in range(3):
            for j in range(3):
                for a in range(3):
                    result[3 * i + j] += self.axes[a][i] * self.axes[a][j]
        return result^


@fieldwise_init
struct MVLEM3DResponse(Movable):
    var force: List[Float64]
    var tangent: _WallMatrix


def mvlem_3d_response(
    geometry: MVLEM3DGeometry,
    wall: MVLEMGeometry,
    u: List[Float64],
    offset: Int,
    state_ids: List[Int],
    state_defs: List[Int],
    definitions: List[UniMaterialDef],
    mut states: List[UniMaterialState],
    initial_tangent: Bool,
    form_tangent: Bool,
    inertia: Bool,
    update_materials: Bool = True,
) -> MVLEM3DResponse:
    var local = geometry.wall_displacement(u)
    var response = mvlem_response(
        wall,
        Span(unsafe_ptr=Pointer(to=local[0]), length=6),
        offset,
        state_ids,
        state_defs,
        definitions,
        states,
        initial_tangent,
        form_tangent,
        update_materials,
    )
    var force: List[Float64] = []
    force.resize(WALL3D_DOFS, 0.0)
    var tangent = geometry.elastic.copy()
    for i in range(WALL3D_DOFS):
        for a in range(6):
            force[i] += geometry.projection[WALL3D_DOFS * a + i] * response.force[a]
        for j in range(WALL3D_DOFS):
            force[i] += geometry.elastic[WALL3D_DOFS * i + j] * u[j]
        if inertia and geometry.density != 0.0:
            # The reference adds the transformed force a second time.
            force[i] *= 2.0
    if form_tangent:
        for a in range(6):
            for b in range(6):
                for i in range(WALL3D_DOFS):
                    var left = geometry.projection[WALL3D_DOFS * a + i] * response.tangent[a][b]
                    for j in range(WALL3D_DOFS):
                        tangent[WALL3D_DOFS * i + j] += (
                            left * geometry.projection[WALL3D_DOFS * b + j]
                        )
    return MVLEM3DResponse(force^, tangent^)


def mvlem_3d_recorded_response(
    geometry: MVLEM3DGeometry,
    wall: MVLEMGeometry,
    u: List[Float64],
    offset: Int,
    state_ids: List[Int],
    states: List[UniMaterialState],
    response: String,
) -> List[Float64]:
    var m = len(wall.fibers)
    if response == "sheardef" or response == "shear_force_deformation":
        ref shear = states[state_ids[offset + 2 * m]]
        if response == "sheardef":
            return [shear.eps_t]
        return [shear.eps_t, shear.sig_t]
    var values: List[Float64] = []
    if response == "fiber_strain" or response == "curvature":
        var local = geometry.wall_displacement(u)
        for fiber in wall.fibers:
            var x = fiber.center
            values.append((-local[1] - x * local[2] + local[4] + x * local[5]) / wall.height)
        if response == "curvature":
            return [
                (values[0] - values[m - 1]) / (wall.fibers[0].center - wall.fibers[m - 1].center)
            ]
        return values^
    if response == "fiber_stress_concrete" or response == "fiber_stress_steel":
        var start = offset if response == "fiber_stress_concrete" else offset + m
        for i in range(m):
            values.append(states[state_ids[start + i]].sig_t)
        return values^
    abort("unsupported MVLEM_3D recorder response: " + response)
