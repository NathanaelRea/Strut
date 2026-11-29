from std.math import sqrt
from std.os import abort
from tag_types import ElementLoadTypeTag

from elements.beam3d import _beam3d_rotation, _beam3d_transform_matrix
from solver.run_case.input_types import ElementLoadInput, SectionInput


def _plane(
    mut matrix: List[List[Float64]],
    v: Int,
    r: Int,
    stride: Int,
    shear: Float64,
    coupling: Float64,
    diagonal: Float64,
    off_diagonal: Float64,
):
    var w = v + stride
    var s = r + stride
    matrix[v][v] = shear
    matrix[w][w] = shear
    matrix[w][v] = -shear
    matrix[v][w] = -shear
    matrix[r][r] = diagonal
    matrix[s][s] = diagonal
    matrix[r][s] = off_diagonal
    matrix[s][r] = off_diagonal
    for rotation in [r, s]:
        matrix[v][rotation] = coupling
        matrix[rotation][v] = coupling
        matrix[w][rotation] = -coupling
        matrix[rotation][w] = -coupling


def _bending(
    mut elastic: List[List[Float64]],
    mut geometric: List[List[Float64]],
    v: Int,
    r: Int,
    stride: Int,
    sign: Float64,
    EI: Float64,
    GA: Float64,
    length: Float64,
):
    var l2 = length * length
    var phi = 12.0 * EI / (l2 * GA)
    var a = EI / (l2 * length * (1.0 + phi))
    _plane(
        elastic,
        v,
        r,
        stride,
        12.0 * a,
        sign * 6.0 * a * length,
        a * l2 * (4.0 + phi),
        a * l2 * (2.0 - phi),
    )
    var b = 1.0 / (30.0 * length * (1.0 + phi) * (1.0 + phi))
    var p = 2.5 * phi * phi + 5.0 * phi
    _plane(
        geometric,
        v,
        r,
        stride,
        b * (12.0 * p + 36.0),
        sign * b * length * 3.0,
        b * l2 * (p + 4.0),
        -b * l2 * (p + 1.0),
    )


def _square(size: Int) -> List[List[Float64]]:
    var matrix = List[List[Float64]](capacity=size)
    for _ in range(size):
        var row: List[Float64] = []
        row.resize(size, 0.0)
        matrix.append(row^)
    return matrix^


def _response(
    sec: SectionInput,
    length: Float64,
    transform: List[List[Float64]],
    u: List[Float64],
    mut tangent: List[List[Float64]],
    mut force: List[Float64],
    initial: Bool = False,
):
    var size = len(transform)
    var stride = size // 2
    var elastic = _square(size)
    var geometric = _square(size)
    var axial = sec.E * sec.A / length
    elastic[0][0] = axial
    elastic[stride][stride] = axial
    elastic[0][stride] = -axial
    elastic[stride][0] = -axial
    if stride == 3:
        _bending(elastic, geometric, 1, 2, stride, 1.0, sec.E * sec.I, sec.shear_rigidity_y, length)
    else:
        _bending(
            elastic, geometric, 1, 5, stride, 1.0, sec.E * sec.Iz, sec.shear_rigidity_y, length
        )
        _bending(
            elastic, geometric, 2, 4, stride, -1.0, sec.E * sec.Iy, sec.shear_rigidity_z, length
        )
        var torsion = sec.G * sec.J / length
        elastic[3][3] = torsion
        elastic[9][9] = torsion
        elastic[3][9] = -torsion
        elastic[9][3] = -torsion
    var local_u: List[Float64] = []
    local_u.resize(size, 0.0)
    for i in range(size):
        for j in range(size):
            local_u[i] += transform[i][j] * u[j]
    var normal = 0.0
    if sec.timoshenko_geom_nonlinear and not initial:
        normal = axial * (local_u[stride] - local_u[0])
    var intermediate = _square(size)
    var local_f: List[Float64] = []
    local_f.resize(size, 0.0)
    for i in range(size):
        for j in range(size):
            var value = elastic[i][j] + normal * geometric[i][j]
            local_f[i] += value * local_u[j]
            for k in range(size):
                intermediate[i][k] += value * transform[j][k]
    tangent = _square(size)
    force = []
    force.resize(size, 0.0)
    for i in range(size):
        for j in range(size):
            force[i] += transform[j][i] * local_f[j]
            for k in range(size):
                tangent[i][k] += transform[j][i] * intermediate[j][k]


def timoshenko_rotation_2d(
    dx: Float64,
    dy: Float64,
    length: Float64,
) -> List[List[Float64]]:
    if length == 0.0:
        abort("zero-length ElasticTimoshenkoBeam")
    var c = dx / length
    var s = dy / length
    var transform = _square(6)
    for offset in [0, 3]:
        transform[offset][offset] = c
        transform[offset][offset + 1] = s
        transform[offset + 1][offset] = -s
        transform[offset + 1][offset + 1] = c
        transform[offset + 2][offset + 2] = 1.0
    return transform^


def elastic_timoshenko_2d(
    sec: SectionInput,
    dx: Float64,
    dy: Float64,
    u: List[Float64],
    mut tangent: List[List[Float64]],
    mut force: List[Float64],
    initial: Bool = False,
):
    var length = sqrt(dx * dx + dy * dy)
    var transform = timoshenko_rotation_2d(dx, dy, length)
    _response(sec, length, transform, u, tangent, force, initial)


def elastic_timoshenko_3d(
    sec: SectionInput,
    dx: Float64,
    dy: Float64,
    dz: Float64,
    has_vecxz: Bool,
    vx: Float64,
    vy: Float64,
    vz: Float64,
    u: List[Float64],
    mut tangent: List[List[Float64]],
    mut force: List[Float64],
    initial: Bool = False,
):
    var length = sqrt(dx * dx + dy * dy + dz * dz)
    var rotation = _beam3d_rotation(0.0, 0.0, 0.0, dx, dy, dz, has_vecxz, vx, vy, vz)
    _response(sec, length, _beam3d_transform_matrix(rotation), u, tangent, force, initial)


def add_timoshenko_uniform_load(
    loads: List[ElementLoadInput],
    offsets: List[Int],
    pool: List[Int],
    element: Int,
    scale: Float64,
    dx: Float64,
    dy: Float64,
    dz: Float64,
    mut force: List[Float64],
    has_vecxz: Bool = False,
    vx: Float64 = 0.0,
    vy: Float64 = 0.0,
    vz: Float64 = 0.0,
):
    if len(offsets) == 0 or offsets[element] == offsets[element + 1]:
        return
    var length = sqrt(dx * dx + dy * dy + dz * dz)
    var x = 0.0
    var y = 0.0
    var z = 0.0
    for i in range(offsets[element], offsets[element + 1]):
        ref load = loads[pool[i]]
        if load.type_tag != ElementLoadTypeTag.BeamUniform:
            abort("ElasticTimoshenkoBeam accepts only beamUniform loads")
        x -= load.wx * scale * (0.5 * length)
        y -= load.wy * scale * (0.5 * length)
        z -= load.wz * scale * (0.5 * length)
    if len(force) == 6:
        var c = dx / length
        var s = dy / length
        force[0] += c * x - s * y
        force[1] += s * x + c * y
        force[2] += y * length / 6.0
        force[3] += c * x - s * y
        force[4] += s * x + c * y
        force[5] -= y * length / 6.0
    else:
        var rotation = _beam3d_rotation(0.0, 0.0, 0.0, dx, dy, dz, has_vecxz, vx, vy, vz)
        for i in range(3):
            var translation = rotation[0][i] * x + rotation[1][i] * y + rotation[2][i] * z
            var moment = (rotation[2][i] * y - rotation[1][i] * z) * length / 6.0
            force[i] += translation
            force[6 + i] += translation
            force[3 + i] += moment
            force[9 + i] -= moment
