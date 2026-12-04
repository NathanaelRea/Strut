from sections.membrane_section import MembraneSection
from std.collections import Array, List
from std.math import hypot
from std.os import abort

comptime MefiVector = SIMD[DType.float64, 4]
comptime MefiOperator = Array[Float64, 36]


def _hermite_end(x: Float64, end: Float64) -> MefiVector:
    var x2 = x * x
    var value = 0.5 + end * (0.75 * x - 0.25 * x2 * x)
    var derivative = end * 0.75 * (1.0 - x2)
    var rotation = 0.25 * (1.0 - x2) * (-x - end)
    var rotation_derivative = 0.25 * (-1.0 + 3.0 * x2 + 2.0 * end * x)
    return MefiVector(value, derivative, rotation, rotation_derivative)


def _section_operator(
    coords: List[MefiVector], xi: Float64, eta: Float64
) -> Tuple[MefiOperator, Float64]:
    var signs_x = MefiVector(-1.0, 1.0, 1.0, -1.0)
    var signs_y = MefiVector(-1.0, -1.0, 1.0, 1.0)
    var jac_xi = MefiVector(0.0)
    var jac_eta = MefiVector(0.0)
    for a in range(4):
        var x = coords[a] - coords[0]
        jac_xi += (0.25 * signs_x[a] * (1.0 + signs_y[a] * eta)) * x
        jac_eta += (0.25 * signs_y[a] * (1.0 + signs_x[a] * xi)) * x
    var det = jac_xi[0] * jac_eta[1] - jac_xi[1] * jac_eta[0]
    if det == 0.0:
        abort("MEFI requires a nonsingular Jacobian")

    var b = MefiOperator(fill=0.0)
    for a in range(4):
        var sx = signs_x[a]
        var sy = signs_y[a]
        var corner_x = a == 1 or a == 2
        var corner_y = a >= 2
        var height = coords[2][1] - coords[1][1] if corner_x else coords[3][1] - coords[0][1]
        var width = coords[2][0] - coords[3][0] if corner_y else coords[1][0] - coords[0][0]
        var hx = _hermite_end(xi, sx)
        var hy = _hermite_end(eta, sy)
        var lx = 0.5 * (1.0 + sx * xi)
        var ly = 0.5 * (1.0 + sy * eta)

        var u_xi = 0.5 * sx * hy[0]
        var u_eta = lx * hy[1]
        var v_xi = ly * hx[1]
        var v_eta = 0.5 * sy * hx[0]
        var ur_xi = -0.25 * height * sx * hy[2]
        var ur_eta = -0.5 * height * lx * hy[3]
        var vr_xi = 0.5 * width * ly * hx[3]
        var vr_eta = 0.25 * width * sy * hx[2]

        # The native MEFI transform uses the transpose of the inverse of its row-wise Jacobian.
        var x_xi = jac_eta[1] / det
        var x_eta = -jac_eta[0] / det
        var y_xi = -jac_xi[1] / det
        var y_eta = jac_xi[0] / det
        var i = 3 * a
        b[i] = x_xi * u_xi + x_eta * u_eta
        b[i + 2] = x_xi * ur_xi + x_eta * ur_eta
        b[12 + i + 1] = y_xi * v_xi + y_eta * v_eta
        b[12 + i + 2] = y_xi * vr_xi + y_eta * vr_eta
        b[24 + i] = y_xi * u_xi + y_eta * u_eta
        b[24 + i + 1] = x_xi * v_xi + x_eta * v_eta
        b[24 + i + 2] = y_xi * ur_xi + y_eta * ur_eta + x_xi * vr_xi + x_eta * vr_eta
    return (b^, det)


@fieldwise_init
struct MefiFiber(Copyable, Movable):
    var section: MembraneSection
    var b: MefiOperator
    var weight: Float64
    var strain: MefiVector
    var stress: MefiVector
    var committed_strain: MefiVector
    var committed_stress: MefiVector

    def add_tangent(self, matrix: Array[Float64, 9], mut stiffness: List[Float64]):
        for i in range(3):
            for a in range(12):
                var left = self.weight * self.b[12 * i + a]
                for j in range(3):
                    var product = left * matrix[3 * i + j]
                    for b in range(12):
                        stiffness[12 * a + b] += product * self.b[12 * j + b]


@fieldwise_init
struct MefiState(Copyable, Movable):
    var fibers: List[MefiFiber]

    def force(self) -> List[Float64]:
        var result: List[Float64] = []
        result.resize(12, 0.0)
        for p in range(len(self.fibers)):
            ref fiber = self.fibers[p]
            for i in range(3):
                for a in range(12):
                    result[a] += fiber.weight * fiber.b[12 * i + a] * fiber.stress[i]
        return result^

    def evaluate(
        mut self, u: List[Float64], form_tangent: Bool, mut stiffness: List[Float64], dt: Float64
    ) -> List[Float64]:
        if form_tangent:
            for k in range(144):
                stiffness[k] = 0.0
        for p in range(len(self.fibers)):
            ref fiber = self.fibers[p]
            var strain = MefiVector(0.0)
            for i in range(3):
                for a in range(12):
                    strain[i] += fiber.b[12 * i + a] * u[a]
            var response = fiber.section.evaluate(strain, dt)
            fiber.strain = strain
            fiber.stress = response[0]
            if form_tangent:
                fiber.add_tangent(response[1], stiffness)
        return self.force()

    def response(self, point: Int, stress: Bool) -> List[Float64]:
        var first = 0 if point < 0 else point
        var last = len(self.fibers) if point < 0 else point + 1
        if last > len(self.fibers):
            abort("MEFI integration point is outside the fiber range")
        var output: List[Float64] = []
        for p in range(first, last):
            var v = self.fibers[p].stress if stress else self.fibers[p].strain
            for i in range(3):
                output.append(v[i])
        return output^

    def commit(mut self):
        for i in range(len(self.fibers)):
            ref fiber = self.fibers[i]
            fiber.section.commit()
            fiber.committed_strain = fiber.strain
            fiber.committed_stress = fiber.stress

    def revert(mut self):
        for i in range(len(self.fibers)):
            ref fiber = self.fibers[i]
            fiber.section.revert()
            fiber.strain = fiber.committed_strain
            fiber.stress = fiber.committed_stress


def prepare_mefi_state(
    coords: List[MefiVector],
    widths: List[Float64],
    sections: List[MembraneSection],
    mut stiffness: List[Float64],
    mut lumped_mass: List[Float64],
) -> MefiState:
    var width = 0.0
    for value in widths:
        width += value
    var side1 = coords[3] - coords[0]
    var side2 = coords[2] - coords[1]
    var h1 = hypot(side1[0], side1[1])
    var h2 = hypot(side2[0], side2[1])
    if h1 == 0.0 or h2 == 0.0 or h1 / h2 < 0.99 or h1 / h2 > 1.01:
        abort("MEFI requires nonzero equal-length side edges")
    for a in [0, 3]:
        var edge = coords[1 if a == 0 else 2] - coords[a]
        var length = hypot(edge[0], edge[1])
        if length == 0.0 or width / length < 0.99 or width / length > 1.01:
            abort("MEFI fiber widths must sum to the width of both end edges")

    var left = -0.5 * width
    var mass = 0.0
    var fibers: List[MefiFiber] = []
    for p in range(len(widths)):
        var x = (left + 0.5 * widths[p]) * (2.0 / width)
        left += widths[p]
        var geometry = _section_operator(coords, x, 0.001)
        var weight = widths[p] * (2.0 / width) * 2.0 * geometry[1]
        var fiber = MefiFiber(
            sections[p].copy(),
            geometry[0].copy(),
            weight,
            MefiVector(0.0),
            MefiVector(0.0),
            MefiVector(0.0),
            MefiVector(0.0),
        )
        fiber.add_tangent(fiber.section.initial_tangent(), stiffness)
        mass += weight * fiber.section.density()
        fibers.append(fiber^)
    for a in range(4):
        lumped_mass[3 * a] = 0.25 * mass
        lumped_mass[3 * a + 1] = 0.25 * mass
    return MefiState(fibers^)
