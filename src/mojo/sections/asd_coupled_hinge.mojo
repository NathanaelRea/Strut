from std.os import abort
from sections.hinge_expression import HingeExpressionEvaluator, hinge_text
from sections.nd_fiber import SectionVector, SectionMatrix, NDSectionResponse
from std.math import atan2, cos, sin, pi, sqrt
from materials.uniaxial.pinching4 import Pinching4History


@fieldwise_init
struct StrengthDomain(Copyable, Movable):
    var axial: List[Float64]
    var moment_y: List[Float64]
    var moment_z: List[Float64]
    var angles: Int

    def moments(self, load: Float64, angle: Float64) -> SIMD[DType.float64, 2]:
        var levels = len(self.axial) // self.angles
        if load <= self.axial[0] or load >= self.axial[(levels - 1) * self.angles]:
            return SIMD[DType.float64, 2](0.0, 0.0)
        var upper = 1
        while self.axial[upper * self.angles] <= load:
            upper += 1
        var i1 = (upper - 1) * self.angles
        var i2 = upper * self.angles
        var span = self.axial[i2] - self.axial[i1]
        var cx = cos(angle)
        var cy = sin(angle)
        for j in range(self.angles):
            var k = (j + 1) % self.angles
            var y1 = (self.moment_y[i2 + j] - self.moment_y[i1 + j]) / span * (
                load - self.axial[i1]
            ) + self.moment_y[i1 + j]
            var z1 = (self.moment_z[i2 + j] - self.moment_z[i1 + j]) / span * (
                load - self.axial[i1]
            ) + self.moment_z[i1 + j]
            var y2 = (self.moment_y[i2 + k] - self.moment_y[i1 + k]) / span * (
                load - self.axial[i1]
            ) + self.moment_y[i1 + k]
            var z2 = (self.moment_z[i2 + k] - self.moment_z[i1 + k]) / span * (
                load - self.axial[i1]
            ) + self.moment_z[i1 + k]
            var l1 = sqrt(y1 * y1 + z1 * z1)
            var l2 = sqrt(y2 * y2 + z2 * z2)
            if l1 == 0 or l2 == 0:
                continue
            var cross = (y1 / l1) * (z2 / l2) - (z1 / l1) * (y2 / l2)
            var left = (y1 / l1) * cy - (z1 / l1) * cx
            var right = cx * (z2 / l2) - cy * (y2 / l2)
            if cross != 0 and cross * left >= 0 and cross * right >= 0:
                var alpha = left / cross
                var beta = right / cross
                var total = alpha + beta
                alpha /= total
                beta /= total
                return SIMD[DType.float64, 2](y1 * beta + y2 * alpha, z1 * beta + z2 * alpha)
        abort("strength domain does not bracket the moment direction")


def hinge_envelope(
    positive: Float64,
    negative: Float64,
    stiffness: Float64,
    cap: Float64,
    postcap: Float64,
    hardening: Float64,
    updated: Bool,
) -> List[Float64]:
    var out = List[Float64]()
    for direction in range(2):
        var strength = positive if direction == 0 else negative
        var sign = 1.0 if direction == 0 else -1.0
        var yield_strain = strength / stiffness
        var third = sign * cap
        var fourth = sign * postcap
        if updated:
            third += yield_strain
            fourth += yield_strain
            if sign * fourth <= sign * third:
                fourth = third * 1.1
        out.extend(
            [
                strength / 5.0,
                yield_strain / 5.0,
                strength,
                yield_strain,
                hardening * strength,
                third,
                0.1 * strength,
                fourth,
            ]
        )
    return out^


struct HingeBendingLaw(Copyable, Movable):
    var envelope: List[Float64]
    var history: Pinching4History
    var committed_strain: Float64
    var committed_stress: Float64
    var strain: Float64
    var stress: Float64
    var tangent: Float64

    def __init__(out self, var envelope: List[Float64], options: List[Float64], cycle: Bool):
        envelope.extend(options.copy())
        self.envelope = envelope^
        self.history = Pinching4History(self.envelope, cycle)
        self.committed_strain = 0
        self.committed_stress = 0
        self.strain = 0
        self.stress = 0
        self.tangent = 0

    def trial(mut self, strain: Float64):
        var upper = self.history.evaluate(
            strain + 1.0e-9, self.committed_strain, self.committed_stress
        )
        var response = self.history.evaluate(strain, self.committed_strain, self.committed_stress)
        self.strain = strain
        self.stress = response[0]
        self.tangent = (upper[0] - self.stress) / 1.0e-9

    def commit(mut self):
        self.history.commit()
        self.committed_strain = self.strain
        self.committed_stress = self.stress

    def update_envelope(mut self, envelope: List[Float64]):
        # Pinching4 refreshes the envelope and re-commits the same deformation
        # after each individual parameter update. Their order affects reloads.
        var order = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]
        for i in order:
            self.envelope[i] = envelope[i]
            var new_law = Pinching4History(self.envelope, self.history.cycle_damage)
            self.history.initial_tangent = new_law.initial_tangent
            self.history.positive = new_law.positive
            self.history.negative = new_law.negative
            self.history.energy_capacity = new_law.energy_capacity
            self.history.positive_strength = 1.0 - self.history.strength_damage_used
            self.history.negative_strength = self.history.positive_strength
            var response = self.history.evaluate(
                self.strain, self.committed_strain, self.committed_stress
            )
            self.stress = response[0]
            self.commit()


@fieldwise_init
struct HingeDefinition(ImplicitlyCopyable, Movable):
    var domain: StrengthDomain
    var stiffness: List[Float64]
    var cap: List[Float64]
    var postcap: List[Float64]
    var hardening: Float64
    var options: List[Float64]
    var cycle: Bool
    var expressions: List[String]

    def __init__(out self, *, copy: Self):
        self.domain = copy.domain.copy()
        self.stiffness = copy.stiffness.copy()
        self.cap = copy.cap.copy()
        self.postcap = copy.postcap.copy()
        self.hardening = copy.hardening
        self.options = copy.options.copy()
        self.cycle = copy.cycle
        self.expressions = copy.expressions.copy()

    def initial_tangent(self) -> SectionMatrix:
        var matrix = SectionMatrix(fill=0.0)
        for i in range(6):
            matrix[7 * i] = self.stiffness[i]
        return matrix^


struct HingeState(Copyable, Movable):
    var bending: List[HingeBendingLaw]
    var tolerance: Float64

    def __init__(out self, definition: HingeDefinition):
        self.bending = []
        self.tolerance = 0
        for i in range(2):
            var p = definition.domain.moments(0, 0.5 * Float64(i) * pi)[i]
            var n = definition.domain.moments(0, pi + 0.5 * Float64(i) * pi)[i]
            self.tolerance = max(self.tolerance, 1.0e-4 * max(p, abs(n)))
            var values = hinge_envelope(
                p,
                n,
                definition.stiffness[1 + i],
                definition.cap[i],
                definition.postcap[i],
                definition.hardening,
                False,
            )
            self.bending.append(HingeBendingLaw(values^, definition.options, definition.cycle))

    def trial(mut self, y: Float64, z: Float64):
        self.bending[0].trial(y)
        self.bending[1].trial(z)

    def commit(
        mut self,
        definition: HingeDefinition,
        force: SectionVector,
        mut expressions: HingeExpressionEvaluator,
    ):
        var axial = force[0]
        var direction = List[Float64]()
        for i in range(2):
            ref law = self.bending[i]
            law.commit()
            var offset = 8 if law.strain < 0 else 0
            var force = law.envelope[offset] / law.envelope[offset + 1] * law.strain
            if abs(force) < self.tolerance:
                force = -self.tolerance if force < 0 else self.tolerance
            direction.append(force)
        var theta = atan2(direction[1], direction[0])
        if theta < 0:
            theta += 2 * pi
        var p = definition.domain.moments(axial, theta)
        theta += pi
        if theta > 2 * pi:
            theta -= 2 * pi
        var n = definition.domain.moments(axial, theta)
        for i in range(2):
            var properties = [definition.stiffness[1 + i], definition.cap[i], definition.postcap[i]]
            for j in range(3):
                ref expression = definition.expressions[2 * j + i]
                if expression != "":
                    try:
                        properties[j] = expressions.value(hinge_text(expression, force, i))
                    except error:
                        abort(String(error))
            var values = hinge_envelope(
                max(p[i], n[i]),
                min(p[i], n[i]),
                properties[0],
                properties[1],
                properties[2],
                definition.hardening,
                True,
            )
            self.bending[i].update_envelope(values)

    def evaluate(mut self, definition: HingeDefinition, strain: SectionVector) -> NDSectionResponse:
        self.trial(strain[1], strain[2])
        var response = NDSectionResponse()
        for i in range(6):
            if i in [1, 2]:
                response.force[i] = self.bending[i - 1].stress
                response.tangent[7 * i] = self.bending[i - 1].tangent
            else:
                var stiffness = definition.stiffness[i]
                response.force[i] = strain[i] * stiffness
                response.tangent[7 * i] = (
                    (strain[i] + 1.0e-9) * stiffness - response.force[i]
                ) / 1.0e-9
        return response^

    def commit_response(
        mut self,
        definition: HingeDefinition,
        mut response: NDSectionResponse,
        mut expressions: HingeExpressionEvaluator,
    ):
        self.commit(definition, response.force, expressions)
        for i in range(2):
            response.force[1 + i] = self.bending[i].stress
