from dense_linalg import invert_section_matrix
from elements.beam_integration import beam_integration_rule
from elements.nd_beam_column import nd_force_beam_response, nd_section_record, section_matvec
from sections.nd_fiber import NDFiberSection, SectionMatrix, SectionVector
from std.collections import List
from std.math import atan2, cosh, sinh, sqrt
from std.os import abort


struct ElasticWarpingBeam2d(Copyable, Movable):
    var dx: Float64
    var dy: Float64
    var length: Float64
    var inverse_length: Float64
    var warping_coefficient: Float64
    var xis: List[Float64]
    var weights: List[Float64]
    var maps: List[SectionMatrix]
    var nd_section: Optional[NDFiberSection]
    var section_flexibility: SectionMatrix
    var basic_stiffness: SectionMatrix

    def __init__(
        out self,
        dx: Float64,
        dy: Float64,
        ea: Float64,
        ei: Float64,
        ga: Float64,
        gb: Float64,
        gc: Float64,
        ej: Float64,
        rule: String,
        points: Int,
        var nd_section: Optional[NDFiberSection] = None,
    ):
        self.dx = dx
        self.dy = dy
        self.length = sqrt(dx * dx + dy * dy)
        self.inverse_length = 1.0 / self.length
        var determinant = ga * gc - gb * gb
        if self.length <= 0.0 or min(min(min(ea, ei), min(ga, gc)), min(ej, determinant)) <= 0.0:
            abort("elastic warping beam requires positive rigidities and length")
        self.warping_coefficient = sqrt(determinant / ej / ga)
        self.xis = []
        self.weights = []
        self.maps = []
        self.nd_section = nd_section^
        self.section_flexibility = SectionMatrix(fill=0.0)
        if self.nd_section:
            _ = self.nd_section.value().allocate(points)
            if not invert_section_matrix(
                self.nd_section.value().initial_tangent, 5, self.section_flexibility
            ):
                abort("singular initial warping section flexibility")
        else:
            self.section_flexibility[0] = 1.0 / ea
            self.section_flexibility[7] = 1.0 / ei
            self.section_flexibility[14] = gc / determinant
            self.section_flexibility[15] = -gb / determinant
            self.section_flexibility[20] = -gb / determinant
            self.section_flexibility[21] = ga / determinant
            self.section_flexibility[28] = 1.0 / ej
        self.basic_stiffness = SectionMatrix(fill=0.0)
        beam_integration_rule(rule, points, self.xis, self.weights)
        var flexibility = SectionMatrix(fill=0.0)
        for p in range(len(self.xis)):
            var map = self.section_map(self.xis[p])
            var measure = self.weights[p] * self.length
            for col in range(5):
                var b = SectionVector(fill=0.0)
                for k in range(5):
                    b[k] = map[6 * k + col]
                var weighted = section_matvec(self.section_flexibility, b, 5)
                for row in range(5):
                    for k in range(5):
                        flexibility[6 * row + col] += measure * map[6 * k + row] * weighted[k]
            self.maps.append(map^)
        if not invert_section_matrix(flexibility, 5, self.basic_stiffness):
            abort("singular elastic warping beam flexibility")

    def section_map(self, xi: Float64) -> SectionMatrix:
        var w = self.warping_coefficient
        var wl = w * self.length
        var wx = wl * xi
        var reflected = wl * (1.0 - xi)
        var denominator = sinh(wl)
        var result = SectionMatrix(fill=0.0)
        result[0] = 1.0
        result[7] = xi - 1.0
        result[9] = xi
        result[13] = self.inverse_length
        result[15] = self.inverse_length
        # Reflect the left-end functions to avoid subtracting the large,
        # nearly equal forward hyperbolic terms near the right end.
        result[20] = w * cosh(reflected) / denominator
        result[22] = w * cosh(wx) / denominator
        result[26] = -sinh(reflected) / denominator
        result[28] = sinh(wx) / denominator
        return result^

    def basic_deformation(self, u: List[Float64]) -> SectionVector:
        var dx = (self.dx + u[4]) - u[0]
        var dy = (self.dy + u[5]) - u[1]
        var length = sqrt(dx * dx + dy * dy)
        var angle = atan2(
            (self.dx * dy - self.dy * dx) * self.inverse_length,
            (self.dx * dx + self.dy * dy) * self.inverse_length,
        )
        return [length - self.length, u[2] - angle, u[3], u[6] - angle, u[7], 0.0]

    def commit(mut self):
        if self.nd_section:
            self.nd_section.value().commit()

    def revert(mut self):
        if self.nd_section:
            self.nd_section.value().revert()

    def evaluate(
        mut self, u: List[Float64], tangent: Bool, mut stiffness: List[Float64]
    ) -> List[Float64]:
        var deformation = self.basic_deformation(u)
        if self.nd_section:
            var loads: List[SectionVector] = []
            loads.resize(len(self.xis), SectionVector(fill=0.0))
            var response = nd_force_beam_response(
                self.nd_section.value(),
                0,
                self.length,
                self.xis,
                self.weights,
                deformation,
                loads,
                warping_maps=self.maps,
            )
            return self.global_response(u, response.force, response.tangent, tangent, stiffness)
        var q = section_matvec(self.basic_stiffness, deformation, 5)
        return self.global_response(u, q, self.basic_stiffness, tangent, stiffness)

    def global_response(
        self,
        u: List[Float64],
        q: SectionVector,
        kb: SectionMatrix,
        tangent: Bool,
        mut stiffness: List[Float64],
    ) -> List[Float64]:
        var dx = (self.dx + u[4]) - u[0]
        var dy = (self.dy + u[5]) - u[1]
        var length = sqrt(dx * dx + dy * dy)
        if length <= 0.0:
            abort("zero-length deformed warping beam")
        var c = dx / length
        var s = dy / length
        var i = 1.0 / length
        var b: List[List[Float64]] = [
            [-c, -s, 0.0, 0.0, c, s, 0.0, 0.0],
            [-s * i, c * i, 1.0, 0.0, s * i, -c * i, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [-s * i, c * i, 0.0, 0.0, s * i, -c * i, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
        var force = List[Float64](length=8, fill=0.0)
        for row in range(8):
            for k in range(5):
                force[row] += b[k][row] * q[k]
        if tangent:
            for row in range(8):
                for col in range(8):
                    var value = 0.0
                    for k in range(5):
                        for l in range(5):
                            value += b[k][row] * kb[6 * k + l] * b[l][col]
                    stiffness[8 * row + col] = value
            var axial = q[0] * i
            var bending = (q[1] + q[3]) * i * i
            var xy = -axial * c * s + bending * (c * c - s * s)
            var geom: List[List[Float64]] = [
                [axial * s * s - 2.0 * bending * c * s, xy],
                [xy, axial * c * c + 2.0 * bending * c * s],
            ]
            for a in range(2):
                for d in range(2):
                    var v = geom[a][d]
                    stiffness[8 * a + d] += v
                    stiffness[8 * a + d + 4] -= v
                    stiffness[8 * (a + 4) + d] -= v
                    stiffness[8 * (a + 4) + d + 4] += v
        return force^

    def record(self, u: List[Float64], name: String, section: Int = 1) -> List[Float64]:
        var v = self.basic_deformation(u)
        if name == "basicDeformation":
            return [v[0], v[1], v[2], v[3], v[4]]
        var q = SectionVector(fill=0.0)
        if self.nd_section:
            ref definition = self.nd_section.value()
            if definition.beam_trial[0]:
                q = definition.beam_trial[0].value().response.force.copy()
        else:
            q = section_matvec(self.basic_stiffness, v, 5)
        if name == "basicForce":
            return [q[0], q[1], q[2], q[3], q[4]]
        if name == "section force" or name == "section deformation":
            if section < 1 or section > len(self.xis):
                abort("elastic warping beam section index out of range")
            if self.nd_section:
                return nd_section_record(
                    self.nd_section.value(), 0, section - 1, name == "section deformation"
                )
            var stress = section_matvec(self.maps[section - 1], q, 5)
            if name == "section deformation":
                stress = section_matvec(self.section_flexibility, stress, 5)
            return [stress[0], stress[1], stress[2], stress[3], stress[4]]
        var scratch: List[Float64] = []
        return self.global_response(u, q, self.basic_stiffness, False, scratch)
