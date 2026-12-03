from std.math import sqrt

from elements.beam3d import _beam3d_rotation, _beam3d_transform_matrix
from elements.elastic_timoshenko import _plane, _square, timoshenko_rotation_2d
from solver.run_case.input_types import ElementInput, NodeInput, SectionInput


def _symmetric(mut matrix: List[List[Float64]], a: Int, b: Int, value: Float64):
    matrix[a][b] = value
    matrix[b][a] = value


def _bending_mass(
    mut local: List[List[Float64]],
    mut rotary: List[List[Float64]],
    v: Int,
    r: Int,
    stride: Int,
    sign: Float64,
    length: Float64,
    rho: Float64,
    area: Float64,
    inertia: Float64,
    rigidity: Float64,
    shear: Float64,
    euler_bernoulli: Bool,
):
    var l2 = length * length
    var phi = 0.0 if euler_bernoulli else 12.0 * rigidity / (l2 * shear)
    var phi2 = phi * phi
    var denominator = (1.0 + phi) * (1.0 + phi)
    var a = rho * length / 210.0 / denominator
    var w = v + stride
    var s = r + stride
    local[v][v] = a * (70.0 * phi2 + 147.0 * phi + 78.0)
    local[w][w] = local[v][v]
    _symmetric(local, v, w, a * (35.0 * phi2 + 63.0 * phi + 27.0))
    local[r][r] = a * l2 / 4.0 * (7.0 * phi2 + 14.0 * phi + 8.0)
    local[s][s] = local[r][r]
    _symmetric(local, r, s, -a * l2 / 4.0 * (7.0 * phi2 + 14.0 * phi + 6.0))
    var near = sign * a * length / 4.0 * (35.0 * phi2 + 77.0 * phi + 44.0)
    var far = -sign * a * length / 4.0 * (35.0 * phi2 + 63.0 * phi + 26.0)
    _symmetric(local, v, r, near)
    _symmetric(local, w, s, -near)
    _symmetric(local, v, s, far)
    _symmetric(local, w, r, -far)
    if euler_bernoulli:
        return
    var b = rho / area * inertia / (30.0 * length * denominator)
    _plane(
        rotary,
        v,
        r,
        stride,
        b * 36.0,
        -sign * b * length * (15.0 * phi - 3.0),
        b * l2 * (10.0 * phi2 + 5.0 * phi + 4.0),
        b * l2 * (5.0 * phi2 - 5.0 * phi - 1.0),
    )


def consistent_beam_mass(
    elem: ElementInput,
    sec: SectionInput,
    a: NodeInput,
    b: NodeInput,
    size: Int,
    euler_bernoulli: Bool = False,
) -> List[Float64]:
    var dx = b.x - a.x
    var dy = b.y - a.y
    var dz = b.z - a.z
    var length = sqrt(dx * dx + dy * dy + dz * dz)
    var stride = size // 2
    var local = _square(size)
    var rotary = _square(size)
    var axial = elem.rho * length / 210.0
    local[0][0] = axial * 70.0
    local[stride][stride] = local[0][0]
    _symmetric(local, 0, stride, axial * 35.0)
    var transform: List[List[Float64]]
    if stride == 3:
        transform = timoshenko_rotation_2d(dx, dy, length)
        _bending_mass(
            local,
            rotary,
            1,
            2,
            stride,
            1.0,
            length,
            elem.rho,
            sec.A,
            sec.I,
            sec.E * sec.I,
            sec.shear_rigidity_y,
            euler_bernoulli,
        )
    else:
        transform = _beam3d_transform_matrix(
            _beam3d_rotation(
                0.0,
                0.0,
                0.0,
                dx,
                dy,
                dz,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
            )
        )
        var torsion = elem.rho / sec.A * sec.J * length / 210.0
        local[3][3] = torsion * 70.0
        local[9][9] = local[3][3]
        _symmetric(local, 3, 9, torsion * 35.0)
        _bending_mass(
            local,
            rotary,
            1,
            5,
            stride,
            1.0,
            length,
            elem.rho,
            sec.A,
            sec.Iz,
            sec.E * sec.Iz,
            sec.shear_rigidity_y,
            euler_bernoulli,
        )
        _bending_mass(
            local,
            rotary,
            2,
            4,
            stride,
            -1.0,
            length,
            elem.rho,
            sec.A,
            sec.Iy,
            sec.E * sec.Iy,
            sec.shear_rigidity_z,
            euler_bernoulli,
        )
    var intermediate = _square(size)
    for i in range(size):
        for j in range(size):
            var value = local[i][j] + rotary[i][j]
            for k in range(size):
                intermediate[i][k] += value * transform[j][k]
    var mass: List[Float64] = []
    mass.resize(size * size, 0.0)
    for i in range(size):
        for j in range(size):
            for k in range(size):
                mass[i * size + k] += transform[j][i] * intermediate[j][k]
    return mass^
