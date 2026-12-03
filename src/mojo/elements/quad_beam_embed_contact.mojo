from std.collections import List
from std.math import abs, sqrt
from std.os import abort

comptime EmbedPoint = SIMD[DType.float64, 2]
comptime EmbedNodes = Array[EmbedPoint, 6]
comptime EmbedDofs = Array[Int, 14]
comptime EmbedVector = Array[Float64, 14]
comptime EmbedShape = SIMD[DType.float64, 4]


def _rotate90(value: EmbedPoint) -> EmbedPoint:
    return EmbedPoint(-value[1], value[0])


def _dot(left: EmbedPoint, right: EmbedPoint) -> Float64:
    return (left * right).reduce_add()


def _norm(value: EmbedPoint) -> Float64:
    return sqrt(_dot(value, value))


def _shape(eta: Float64) -> EmbedShape:
    var eta2 = eta * eta
    var eta3 = eta2 * eta
    return EmbedShape(
        1.0 - 3.0 * eta2 + 2.0 * eta3,
        eta - 2.0 * eta2 + eta3,
        3.0 * eta2 - 2.0 * eta3,
        -eta2 + eta3,
    )


def _shape_derivative(eta: Float64) -> EmbedShape:
    var eta2 = eta * eta
    return EmbedShape(
        -6.0 * eta + 6.0 * eta2,
        1.0 - 4.0 * eta + 3.0 * eta2,
        6.0 * eta - 6.0 * eta2,
        -2.0 * eta + 3.0 * eta2,
    )


struct QuadBeamContactState(Copyable, Movable):
    var displacement: EmbedVector
    var beam_a: EmbedPoint
    var beam_b: EmbedPoint
    var beam_point: EmbedPoint
    var solid_point: EmbedPoint
    var normal_stress: Float64
    var shear_stress: Float64
    var jacobian: Float64
    var slip_sign: Float64
    var active: Bool
    var stuck: Bool

    def __init__(out self):
        self.displacement = EmbedVector(fill=0.0)
        self.beam_a = EmbedPoint(0.0)
        self.beam_b = EmbedPoint(0.0)
        self.beam_point = EmbedPoint(0.0)
        self.solid_point = EmbedPoint(0.0)
        self.normal_stress = 0.0
        self.shear_stress = 0.0
        self.jacobian = 0.0
        self.slip_sign = 0.0
        self.active = False
        self.stuck = True


struct QuadBeamEmbedContact(Movable):
    var dofs: EmbedDofs
    var coordinates: EmbedNodes
    var contact_shape: EmbedShape
    var solid_shape: EmbedShape
    var contact_derivative: EmbedShape
    var intersections: Array[Float64, 2]
    var length: Float64
    var normal_penalty: Float64
    var shear_penalty: Float64
    var friction: Float64
    var perimeter: Float64
    var intersects: Bool
    var prior: QuadBeamContactState
    var trial: QuadBeamContactState

    def __init__(
        out self,
        dofs: EmbedDofs,
        coordinates: EmbedNodes,
        properties: Tuple[Float64, Float64, Float64, Float64],
    ):
        self.dofs = dofs.copy()
        self.coordinates = coordinates.copy()
        self.perimeter = 2.0 * 3.14159265359 * properties[0]
        self.friction = properties[1]
        self.normal_penalty = properties[2]
        self.shear_penalty = properties[3]
        var chord = coordinates[5] - coordinates[4]
        self.length = _norm(chord)
        if self.length == 0.0:
            abort("QuadBeamEmbedContact requires nonzero beam length")
        self.intersections = Array[Float64, 2](fill=0.0)
        self.intersects = False
        var count = 0
        var natural = EmbedPoint(0.0)
        var corners: Array[EmbedPoint, 4] = [
            EmbedPoint(-1.0, -1.0),
            EmbedPoint(1.0, -1.0),
            EmbedPoint(1.0, 1.0),
            EmbedPoint(-1.0, 1.0),
        ]
        for i in range(4):
            var j = (i + 1) % 4
            var di = _dot(_rotate90(chord), coordinates[i] - coordinates[4])
            var dj = _dot(_rotate90(chord), coordinates[j] - coordinates[4])
            var edge_fraction: Float64
            if abs(di) < 1.0e-10:
                edge_fraction = 0.0
            elif di * dj < -1.0e-10:
                edge_fraction = di / (di - dj)
            else:
                continue
            if count < 2:
                var point = coordinates[i] + edge_fraction * (coordinates[j] - coordinates[i])
                # OpenSees takes the distance along the line without a sign.
                self.intersections[count] = _norm(point - coordinates[4]) / self.length
                natural += corners[i] + edge_fraction * (corners[j] - corners[i])
            count += 1
        self.intersects = count == 2
        natural *= 0.5
        var h = EmbedPoint(1.0) - natural
        var g = EmbedPoint(1.0) + natural
        self.solid_shape = 0.25 * EmbedShape(h[0] * h[1], g[0] * h[1], g[0] * g[1], h[0] * g[1])
        var center = 0.5 * (self.intersections[0] + self.intersections[1])
        self.contact_shape = _shape(center)
        self.contact_derivative = _shape_derivative(center)
        self.prior = QuadBeamContactState()
        self.trial = QuadBeamContactState()
        self.prior.beam_a = chord / self.length
        self.prior.beam_b = self.prior.beam_a
        self.prior.active = self.intersects
        self.prior.beam_point = self.beam_interpolation(
            self.contact_shape, coordinates[4], coordinates[5], self.prior.beam_a, self.prior.beam_b
        )
        for i in range(4):
            self.prior.solid_point += self.solid_shape[i] * coordinates[i]
        self.prior.jacobian = self.jacobian(
            coordinates[4], coordinates[5], self.prior.beam_a, self.prior.beam_b
        )
        self.trial = self.prior.copy()

    def beam_interpolation(
        self, shape: EmbedShape, first: EmbedPoint, last: EmbedPoint, a: EmbedPoint, b: EmbedPoint
    ) -> EmbedPoint:
        return (
            shape[0] * first
            + shape[1] * self.length * a
            + shape[2] * last
            + shape[3] * self.length * b
        )

    def jacobian(
        self, first: EmbedPoint, last: EmbedPoint, a: EmbedPoint, b: EmbedPoint
    ) -> Float64:
        var left = self.intersections[0]
        var right = self.intersections[1]
        var x0 = self.beam_interpolation(_shape(left), first, last, a, b)
        var x1 = self.beam_interpolation(_shape(right), first, last, a, b)
        var t0 = self.beam_interpolation(_shape_derivative(left), first, last, a, b)
        var t1 = self.beam_interpolation(_shape_derivative(right), first, last, a, b)
        var length = _norm(x1 - x0)
        return _norm(1.5 * (x1 - x0) - 0.25 * length * (t0 + t1))

    def axis(self) -> EmbedPoint:
        var axis = self.beam_interpolation(
            self.contact_derivative,
            self.coordinates[4],
            self.coordinates[5],
            self.prior.beam_a,
            self.prior.beam_b,
        )
        return axis / _norm(axis)

    def projection(self, axis: EmbedPoint) -> EmbedVector:
        var row = EmbedVector(fill=0.0)
        for i in range(4):
            row[2 * i] = self.solid_shape[i] * axis[0]
            row[2 * i + 1] = self.solid_shape[i] * axis[1]
        for i in range(2):
            var p = 8 + 3 * i
            var direction = self.prior.beam_a if i == 0 else self.prior.beam_b
            row[p] = -self.contact_shape[2 * i] * axis[0]
            row[p + 1] = -self.contact_shape[2 * i] * axis[1]
            row[p + 2] = (
                -self.contact_shape[2 * i + 1] * self.length * _dot(axis, _rotate90(direction))
            )
        return row^

    def commit(mut self):
        self.prior = self.trial.copy()

    def revert(mut self):
        self.trial = self.prior.copy()

    def evaluate(
        mut self, u: List[Float64], tangent: Bool, mut matrix: List[Float64]
    ) -> List[Float64]:
        var result = List[Float64](length=14, fill=0.0)
        if tangent:
            matrix = []
            matrix.resize(196, 0.0)
        if not self.intersects:
            return result^
        var changed = False
        var displacement = EmbedVector(fill=0.0)
        for i in range(14):
            displacement[i] = u[self.dofs[i]]
            changed = changed or displacement[i] != self.prior.displacement[i]
        var tau = self.axis()
        var normal = _rotate90(tau)
        if changed:
            self.trial = self.prior.copy()
            self.trial.displacement = displacement.copy()
            self.trial.beam_a = self.prior.beam_a + (
                displacement[10] - self.prior.displacement[10]
            ) * _rotate90(self.prior.beam_a)
            self.trial.beam_b = self.prior.beam_b + (
                displacement[13] - self.prior.displacement[13]
            ) * _rotate90(self.prior.beam_b)
            var first = self.coordinates[4] + EmbedPoint(displacement[8], displacement[9])
            var last = self.coordinates[5] + EmbedPoint(displacement[11], displacement[12])
            self.trial.beam_point = self.beam_interpolation(
                self.contact_shape, first, last, self.trial.beam_a, self.trial.beam_b
            )
            self.trial.solid_point = EmbedPoint(0.0)
            for i in range(4):
                self.trial.solid_point += self.solid_shape[i] * (
                    self.coordinates[i] + EmbedPoint(displacement[2 * i], displacement[2 * i + 1])
                )
            var gap = _dot(normal, self.trial.solid_point - self.trial.beam_point)
            self.trial.active = gap <= 0.0
            self.trial.normal_stress = 0.0
            self.trial.shear_stress = 0.0
            self.trial.slip_sign = 0.0
            self.trial.jacobian = self.jacobian(first, last, self.trial.beam_a, self.trial.beam_b)
            if self.trial.active:
                self.trial.normal_stress = self.normal_penalty * gap
                var slip = _dot(
                    tau,
                    (self.trial.solid_point - self.prior.solid_point)
                    - (self.trial.beam_point - self.prior.beam_point),
                )
                var stress = self.prior.shear_stress + self.shear_penalty * slip
                var limit = abs(self.friction * self.trial.normal_stress)
                self.trial.stuck = abs(stress) <= limit
                if self.prior.shear_stress != 0.0:
                    self.trial.slip_sign = 1.0 if self.prior.shear_stress > 0.0 else -1.0
                self.trial.shear_stress = (
                    stress if self.trial.stuck else limit * self.trial.slip_sign
                )
        else:
            self.revert()
        if not self.trial.active:
            return result^
        var bn = self.projection(normal)
        var bs = self.projection(tau)
        self.fill_force(bn, bs, result)
        if tangent:
            var factor = self.trial.jacobian * self.perimeter
            for i in range(14):
                for j in range(14):
                    var k = self.normal_penalty * bn[i] * bn[j]
                    if self.trial.stuck:
                        k -= self.shear_penalty * bs[i] * bs[j]
                    else:
                        k += (
                            self.normal_penalty
                            * self.trial.slip_sign
                            * self.friction
                            * bs[i]
                            * bn[j]
                        )
                    matrix[14 * i + j] = factor * k
        return result^

    def fill_force(self, bn: EmbedVector, bs: EmbedVector, mut result: List[Float64]):
        var scale = self.trial.jacobian * self.perimeter
        for i in range(14):
            result[i] = (self.trial.normal_stress * bn[i] - self.trial.shear_stress * bs[i]) * scale

    def response(self, kind: String) -> List[Float64]:
        if kind in ["stress", "stresses"]:
            return [
                self.trial.normal_stress,
                self.trial.shear_stress,
                1.0 if self.trial.stuck else 0.0,
            ]
        if kind in ["Force", "Forces"]:
            var scale = self.trial.jacobian * self.perimeter
            return [self.trial.normal_stress * scale, self.trial.shear_stress * scale]
        var result = List[Float64](length=14, fill=0.0)
        if self.trial.active:
            var axis = self.axis()
            self.fill_force(self.projection(_rotate90(axis)), self.projection(axis), result)
        if kind in ["beamForce", "beamForces"]:
            var beam: List[Float64] = []
            for i in range(8, 14):
                beam.append(result[i])
            return beam^
        if kind in ["solidForce", "solidForces"]:
            result.resize(8, 0.0)
        return result^
