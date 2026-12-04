from std.collections import Array, List
from std.math import sqrt
from std.os import abort

comptime AcousticPoint = SIMD[DType.float64, 2]
comptime AcousticPoints = Array[AcousticPoint, 4]
comptime _Four = SIMD[DType.float64, 4]


@fieldwise_init
struct AcousticProperties(ImplicitlyCopyable, Movable):
    var wave_speed: Float64
    var pressure_reflection: Float64
    var gravity: Float64
    var density: Float64


struct AcousticMatrices(Copyable, Movable):
    var stiffness: List[Float64]
    var mass: List[Float64]
    var damping: List[Float64]

    def __init__(out self, n: Int):
        self.stiffness = []
        self.stiffness.resize(n * n, 0.0)
        self.mass = []
        self.mass.resize(n * n, 0.0)
        self.damping = []
        self.damping.resize(n * n, 0.0)

    def assemble_force(self, dofs: List[Int], u: List[Float64], mut force: List[Float64]):
        var n = len(dofs)
        force.resize(n, 0.0)
        for i in range(n):
            force[i] = 0.0
            for j in range(n):
                force[i] += self.stiffness[i * n + j] * u[dofs[j]]


def acoustic_fluid_matrices(
    points: AcousticPoints,
    speed: Float64,
    thickness: Float64,
) -> AcousticMatrices:
    if speed == 0.0:
        abort("FSIFluidElement2D requires nonzero wave speed")
    var operators = AcousticMatrices(4)
    var gauss = 0.577350269189626
    var mass_scale = 1.0 / (speed * speed)
    for s in [-gauss, gauss]:
        for t in [-gauss, gauss]:
            var n = 0.25 * _Four(
                (1.0 - s) * (1.0 - t),
                (1.0 + s) * (1.0 - t),
                (1.0 + s) * (1.0 + t),
                (1.0 - s) * (1.0 + t),
            )
            var ds = 0.25 * _Four(t - 1.0, 1.0 - t, 1.0 + t, -1.0 - t)
            var dt = 0.25 * _Four(s - 1.0, -1.0 - s, 1.0 + s, 1.0 - s)
            var js = AcousticPoint(0.0)
            var jt = AcousticPoint(0.0)
            for i in range(4):
                js += ds[i] * points[i]
                jt += dt[i] * points[i]
            var determinant = js[0] * jt[1] - js[1] * jt[0]
            if determinant == 0.0:
                abort("FSIFluidElement2D requires a nonsingular element mapping")
            var dx = (jt[1] * ds - js[1] * dt) / determinant
            var dy = (js[0] * dt - jt[0] * ds) / determinant
            var volume = determinant * thickness
            for i in range(4):
                for j in range(4):
                    operators.stiffness[4 * i + j] += volume * (dx[i] * dx[j] + dy[i] * dy[j])
                    operators.mass[4 * i + j] += volume * mass_scale * n[i] * n[j]
    return operators^


def _edge_length(chord: AcousticPoint) -> Float64:
    var length = sqrt(chord[0] * chord[0] + chord[1] * chord[1])
    if length == 0.0:
        abort("FSI boundary/interface requires distinct nodes")
    return length


def acoustic_interface_matrices(
    chord: AcousticPoint,
    density: Float64,
    thickness: Float64,
) -> AcousticMatrices:
    var operators = AcousticMatrices(6)
    var length = _edge_length(chord)
    var normal = AcousticPoint(chord[1], -chord[0]) / length
    var scale = length * thickness / 6.0
    for i in range(2):
        var pressure = 3 * i + 2
        for j in range(2):
            var weight = 2.0 * scale if i == j else scale
            for d in range(2):
                var displacement = 3 * j + d
                var coupling = weight * normal[d]
                operators.stiffness[6 * displacement + pressure] = -coupling
                operators.mass[6 * pressure + displacement] = density * coupling
    return operators^


def acoustic_boundary_matrices(
    chord: AcousticPoint,
    properties: AcousticProperties,
    thickness: Float64,
) -> AcousticMatrices:
    var operators = AcousticMatrices(2)
    var scale = _edge_length(chord) * thickness / 6.0
    var c = properties.wave_speed
    var alpha = properties.pressure_reflection
    var gravity = properties.gravity
    var damping = (1.0 - alpha) / (1.0 + alpha) / c if c != 0.0 else 0.0
    var mass = 1.0 / gravity if gravity != 0.0 else 0.0
    for i in range(2):
        for j in range(2):
            var weight = 2.0 * scale if i == j else scale
            operators.damping[2 * i + j] = weight * damping
            operators.mass[2 * i + j] = weight * mass
    return operators^
