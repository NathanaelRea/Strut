from std.math import sqrt
from std.os import abort
from elements.beam_integration import beam_integration_rule
from sections.interaction import InteractionSection, StripVector


struct InteractionBeam(Copyable, Movable):
    var length: Float64
    var rotation_center: Float64
    var fixed_end: List[Float64]
    var cosine: Float64
    var sine: Float64
    var sections: List[InteractionSection]
    var operators: List[List[Float64]]
    var weights: List[Float64]
    var force: List[Float64]

    def __init__(
        out self,
        dx: Float64,
        dy: Float64,
        rotation_center: Float64,
        var sections: List[InteractionSection],
    ):
        self.length = sqrt(dx * dx + dy * dy)
        if self.length == 0:
            abort("dispBeamColumnInt requires a nonzero length")
        self.rotation_center = rotation_center
        self.fixed_end = List[Float64](length=6, fill=0)
        self.sections = sections^
        self.operators = []
        self.weights = []
        self.force = List[Float64](length=6, fill=0)
        var points = List[Float64]()
        beam_integration_rule("Legendre", len(self.sections), points, self.weights)
        var c = dx / self.length
        var s = dy / self.length
        self.cosine = c
        self.sine = s
        for i in range(len(points)):
            var xi = 2 * points[i] - 1
            var bending = (-1 + 3 * (1 - 2 * rotation_center) * xi) / self.length
            var B: List[Float64] = [
                -c / self.length,
                -s / self.length,
                0,
                c / self.length,
                s / self.length,
                0,
                0,
                0,
                bending,
                0,
                0,
                -bending,
                s / self.length,
                -c / self.length,
                -rotation_center,
                -s / self.length,
                c / self.length,
                rotation_center - 1,
            ]
            self.operators.append(B^)
            self.weights[i] *= self.length

    def local(self, values: List[Float64]) -> List[Float64]:
        var local = values.copy()
        for i in [0, 3]:
            local[i] = self.cosine * values[i] + self.sine * values[i + 1]
            local[i + 1] = -self.sine * values[i] + self.cosine * values[i + 1]
        return local^

    def add_fixed_end(
        mut self, axial: Float64, shear: Float64, end_moment: Float64, fraction: Float64
    ):
        var x = self.cosine * axial - self.sine * shear
        var y = self.sine * axial + self.cosine * shear
        self.fixed_end[0] += (1 - fraction) * x
        self.fixed_end[1] += (1 - fraction) * y
        self.fixed_end[2] += end_moment
        self.fixed_end[3] += fraction * x
        self.fixed_end[4] += fraction * y
        self.fixed_end[5] -= end_moment

    def evaluate(
        mut self, u: List[Float64], form_tangent: Bool, mut stiffness: List[Float64]
    ) -> List[Float64]:
        self.force = self.fixed_end.copy()
        if form_tangent:
            stiffness = List[Float64](length=36, fill=0)
        for p in range(len(self.sections)):
            ref B = self.operators[p]
            ref section = self.sections[p]
            var strain = StripVector(0)
            for i in range(3):
                for j in range(6):
                    strain[i] += B[6 * i + j] * u[j]
            section.evaluate(strain, self.length)
            for i in range(3):
                for a in range(6):
                    var left = self.weights[p] * B[6 * i + a]
                    self.force[a] += left * section.force[i]
                    if form_tangent:
                        for j in range(3):
                            var coefficient = left * section.tangent[3 * i + j]
                            for b in range(6):
                                stiffness[6 * a + b] += coefficient * B[6 * j + b]
        return self.force.copy()

    def commit(mut self):
        for i in range(len(self.sections)):
            self.sections[i].commit()

    def revert(mut self):
        for i in range(len(self.sections)):
            self.sections[i].revert(self.length)
        for a in range(6):
            self.force[a] = self.fixed_end[a]
            for p in range(len(self.sections)):
                for i in range(3):
                    self.force[a] += (
                        self.weights[p] * self.operators[p][6 * i + a] * self.sections[p].force[i]
                    )
