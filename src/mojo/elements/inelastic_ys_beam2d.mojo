from sections.orbison_yield_section import (
    OrbisonSection,
    OrbisonSectionPoint,
    OrbisonSurface,
    _drift,
    _gradient,
    _intersect,
    _location,
)
from elements.linear_yield_cycle import LinearYieldCycle
from std.collections import List
from std.math import atan, sqrt
from std.os import abort


comptime BeamVector = SIMD[DType.float64, 8]
comptime SurfacePoint = SIMD[DType.float64, 2]


@fieldwise_init
struct InelasticYSBeamProperties(ImplicitlyCopyable):
    var ea: Float64
    var ei: Float64
    var ea_compression: Float64
    var ei_negative: Float64
    var asymmetric: Bool
    var cyclic: Optional[SIMD[DType.float64, 4]]
    var end_i: OrbisonSurface
    var end_j: OrbisonSurface


struct InelasticYSBeam2d(Copyable, Movable):
    var props: InelasticYSBeamProperties
    var dx: Float64
    var dy: Float64
    var length: Float64
    var c: Float64
    var s: Float64
    var committed_u: BeamVector
    var committed_f: BeamVector
    var trial_u: BeamVector
    var trial_f: BeamVector
    var committed_natural: BeamVector
    var trial_natural: BeamVector
    var split_step: Bool
    var end_points: List[OrbisonSectionPoint]
    var cycle: Optional[LinearYieldCycle]

    def __init__(out self, props: InelasticYSBeamProperties, dx: Float64, dy: Float64):
        self.props = props
        self.dx = dx
        self.dy = dy
        self.length = sqrt(dx * dx + dy * dy)
        if self.length == 0.0:
            abort("inelastic yield surface beam has zero length")
        self.c = dx / self.length
        self.s = dy / self.length
        self.committed_u = BeamVector(0.0)
        self.committed_f = BeamVector(0.0)
        self.trial_u = BeamVector(0.0)
        self.trial_f = BeamVector(0.0)
        self.committed_natural = BeamVector(0.0)
        self.trial_natural = BeamVector(0.0)
        self.split_step = False
        self.cycle = None
        if props.cyclic:
            self.cycle = LinearYieldCycle(props.cyclic.value())
        self.end_points = [
            OrbisonSectionPoint(OrbisonSection(props.end_i, 0.0, 0.0, 0.0, False)),
            OrbisonSectionPoint(OrbisonSection(props.end_j, 0.0, 0.0, 0.0, False)),
        ]

    def _stiffness(mut self) -> List[BeamVector]:
        var L = self.length
        var P = self.committed_f[3]
        var a = self.props.ea / L
        var ei = self.props.ei
        if self.cycle:
            ei *= self.cycle.value().stiffness_factor()
        var b = 12.0 * ei / (L * L * L)
        var c = 6.0 * ei / (L * L)
        var d = 4.0 * ei / L
        var e = 2.0 * ei / L
        var c_j = c
        var d_j = d
        if self.props.asymmetric:
            var rotation_i = self.trial_natural[2]
            var rotation_j = self.trial_natural[5]
            var left = L
            var right = 0.0
            var ei_i = self.props.ei
            var ei_j = self.props.ei
            var product = rotation_i * rotation_j
            if product < 0.0 or abs(product) < 1.0e-10:
                if rotation_i > 0.0 or rotation_j < 0.0:
                    ei_i = self.props.ei_negative
                    ei_j = self.props.ei_negative
            else:
                var rotation = abs(rotation_i) + abs(rotation_j)
                left = 0.0 if rotation < 1.0e-10 else abs(rotation_i) * L / rotation
                right = L - left
                if rotation_i > 0.0:
                    ei_i = self.props.ei_negative
                else:
                    ei_j = self.props.ei_negative
            if self.trial_natural[3] < 0.0:
                a = self.props.ea_compression / L
            var l2 = left * left
            var l3 = l2 * left
            var r2 = right * right
            var r3 = r2 * right
            var ii = ei_i * ei_j
            var denominator = (
                ei_j * ei_j * l2 * l2
                + ii * (4.0 * l3 * right + 6.0 * l2 * r2 + 4.0 * left * r3)
                + ei_i * ei_i * r2 * r2
            )
            var scale = ii / denominator
            b = 12.0 * scale * (ei_j * left + ei_i * right)
            c = 6.0 * scale * (ei_j * l2 + ei_i * (2.0 * left * right + r2))
            c_j = 6.0 * scale * (ei_j * (l2 + 2.0 * left * right) + ei_i * r2)
            d = 4.0 * scale * (ei_j * l3 + ei_i * (3.0 * l2 * right + 3.0 * left * r2 + r3))
            d_j = 4.0 * scale * (ei_j * (l3 + 3.0 * l2 * right + 3.0 * left * r2) + ei_i * r3)
            e = 2.0 * scale * (ei_j * (l3 + 3.0 * l2 * right) + ei_i * (3.0 * left * r2 + r3))
        a += P / L
        b += 1.2 * P / L
        c += P / 10.0
        c_j += P / 10.0
        d += 2.0 * P * L / 15.0
        d_j += 2.0 * P * L / 15.0
        e -= P * L / 30.0
        return [
            BeamVector(a, 0.0, 0.0, -a, 0.0, 0.0, 0.0, 0.0),
            BeamVector(0.0, b, c, 0.0, -b, c_j, 0.0, 0.0),
            BeamVector(0.0, c, d, 0.0, -c, e, 0.0, 0.0),
            BeamVector(-a, 0.0, 0.0, a, 0.0, 0.0, 0.0, 0.0),
            BeamVector(0.0, -b, -c, 0.0, b, -c_j, 0.0, 0.0),
            BeamVector(0.0, c_j, e, 0.0, -c_j, d_j, 0.0, 0.0),
        ]

    def _axes(self, end: Int) -> SurfacePoint:
        if end == 0:
            var capacity = self.props.end_i.capacity
            return SurfacePoint(-capacity[0], capacity[1])
        var capacity = self.props.end_j.capacity
        return SurfacePoint(capacity[0], -capacity[1])

    def _point(self, f: BeamVector, end: Int) -> SurfacePoint:
        ref state = self.end_points[end // 3]
        return (SurfacePoint(f[end + 2], f[end]) / self._axes(end) - state.shift) / state.scale

    def _project(self, var f: BeamVector, end: Int, mode: Int) -> BeamVector:
        var point = self._point(f, end)
        var surface = self.props.end_i if end == 0 else self.props.end_j
        var drift = _drift(surface, point)
        var location = _location(drift)
        if location == 0:
            return f
        var inside = SurfacePoint(0.0)
        if mode == 0:
            inside = self._point(self.committed_f, end)
        elif mode == 3:
            inside[1] = point[1]
            if drift < 0.0:
                point[0] += 1.0 if point[0] >= 0.0 else -1.0
        ref state = self.end_points[end // 3]
        var projected = (
            _intersect(surface, inside, point) * state.scale + state.shift
        ) * self._axes(end)
        f[end + 2] = projected[0]
        f[end] = projected[1]
        return f

    def _location_at(self, force: BeamVector, end: Int) -> Int:
        var surface = self.props.end_i if end == 0 else self.props.end_j
        return _location(_drift(surface, self._point(force, end)))

    def _balance(self, var force: BeamVector, yield_i: Bool, yield_j: Bool) -> BeamVector:
        var axial = (abs(force[0]) + abs(force[3])) / 2.0
        for end in range(0, 6, 3):
            force[end] = -axial if force[end] < 0.0 else axial
        if yield_i:
            force = self._project(force, 0, 3)
        if yield_j:
            force = self._project(force, 3, 3)
        force[1] = (force[2] + force[5]) / self.length
        force[4] = -force[1]
        return force

    def _yield_gradient(self, f: BeamVector, end: Int) -> BeamVector:
        var point = self._point(f, end)
        var surface = self.props.end_i if end == 0 else self.props.end_j
        ref state = self.end_points[end // 3]
        var direction = _gradient(surface, point, surface.capacity * state.dimensional_scale)
        var g = BeamVector(0.0)
        g[end] = -direction[0] if end == 0 else direction[0]
        g[end + 2] = -direction[1] if end == 0 else direction[1]
        return g

    def _end_hardening(self, end: Int, direction: BeamVector) -> Float64:
        var surface = self.props.end_i if end == 0 else self.props.end_j
        ref state = self.end_points[end // 3]
        if state.frozen:
            return 0.0
        var hardening = state._hardening(surface.evolution)
        var axial = direction[end]
        var moment = direction[end + 2]
        return hardening[1] * axial * axial + hardening[0] * moment * moment

    def _evolve_end(
        mut self, end: Int, force: BeamVector, direction: BeamVector, multiplier: Float64
    ):
        var point = self._point(force, end)
        var surface = self.props.end_i if end == 0 else self.props.end_j
        if _location(_drift(surface, point)) == 0:
            var sign = -1.0 if end == 0 else 1.0
            self.end_points[end // 3]._evolve(
                surface,
                multiplier,
                sign * SurfacePoint(direction[end], direction[end + 2]),
                point,
            )

    def _single_direction(
        self,
        local: List[BeamVector],
        predictor: BeamVector,
        surface: BeamVector,
        end: Int,
    ) -> Tuple[BeamVector, BeamVector, Float64, Float64]:
        var gradient = self._yield_gradient(surface, end)
        var kg = BeamVector(0.0)
        for i in range(6):
            kg[i] = (local[i] * gradient).reduce_add()
        var denominator = (gradient * kg).reduce_add() + self._end_hardening(end, gradient)
        var increment = (gradient * (predictor - surface)).reduce_add()
        var multiplier = increment / denominator if denominator != 0.0 else 0.0
        return gradient, kg, denominator, 0.0 if abs(multiplier) < 1.0e-8 else multiplier

    def _split(
        mut self, mut local: List[BeamVector], predictor: BeamVector, end: Int
    ) -> BeamVector:
        var projected = self._project(predictor, end, 0)
        var from_commit = projected - self.committed_f
        var increment = predictor - self.committed_f
        var full = sqrt(increment[end] * increment[end] + increment[end + 2] * increment[end + 2])
        if full == 0.0:
            return predictor
        var ratio = (
            sqrt(from_commit[end] * from_commit[end] + from_commit[end + 2] * from_commit[end + 2])
            / full
        )
        var substep = self.committed_f + ratio * increment
        var drift_end = 3 - end
        var direction = self._single_direction(local, substep, self.committed_f, drift_end)
        self._evolve_end(drift_end, self.committed_f, direction[0], max(0.0, direction[3]))
        var intermediate = self._balance(substep, True, True)
        var remaining = intermediate + (1.0 - ratio) * increment
        return self._two_end_correction(local, remaining, intermediate, True, False, True)

    def _two_end_predictor(
        mut self, mut local: List[BeamVector], predictor: BeamVector, drift: Bool, tangent: Bool
    ) -> BeamVector:
        var surface = self.committed_f
        if not drift:
            surface = self._project(self._project(predictor, 0, 1), 3, 1)
        if abs(surface[0]) != abs(surface[3]):
            surface = self._balance(surface, True, True)
            surface = self._project(self._project(surface, 0, 3), 3, 3)
        return self._two_end_correction(local, predictor, surface, drift, tangent and drift, False)

    def _two_end_correction(
        mut self,
        mut local: List[BeamVector],
        predictor: BeamVector,
        surface: BeamVector,
        hardening: Bool,
        tangent: Bool,
        retain_increment: Bool,
    ) -> BeamVector:
        var g_i = self._yield_gradient(surface, 0)
        var g_j = self._yield_gradient(surface, 3)
        var kg_i = BeamVector(0.0)
        var kg_j = BeamVector(0.0)
        for i in range(6):
            kg_i[i] = (local[i] * g_i).reduce_add()
            kg_j[i] = (local[i] * g_j).reduce_add()
        var k_ii = (g_i * kg_i).reduce_add()
        var k_ij = (g_i * kg_j).reduce_add()
        var k_jj = (g_j * kg_j).reduce_add()
        if hardening:
            k_ii += self._end_hardening(0, g_i)
            k_jj += self._end_hardening(3, g_j)
        var df = predictor - surface
        var p_i = (g_i * df).reduce_add()
        var p_j = (g_j * df).reduce_add()
        var det = k_ii * k_jj - k_ij * k_ij
        var lambda_i = 0.0
        var lambda_j = 0.0
        if det != 0.0:
            lambda_i = (p_i * k_jj - p_j * k_ij) / det
            lambda_j = (p_j * k_ii - p_i * k_ij) / det
        if abs(lambda_i) < 1.0e-8:
            lambda_i = 0.0
        if abs(lambda_j) < 1.0e-8:
            lambda_j = 0.0
        if tangent and not self.split_step and lambda_i >= 0.0 and lambda_j >= 0.0:
            if abs(det) < 1.0e-8:
                det = 1.0e-8
            for i in range(6):
                var v_i = (kg_i[i] * k_jj - kg_j[i] * k_ij) / det
                var v_j = (kg_j[i] * k_ii - kg_i[i] * k_ij) / det
                local[i] -= v_i * kg_i + v_j * kg_j
        lambda_i = max(0.0, lambda_i)
        lambda_j = max(0.0, lambda_j)
        self._evolve_end(0, surface, g_i, lambda_i)
        self._evolve_end(3, surface, g_j, lambda_j)
        if retain_increment:
            return predictor
        return predictor - lambda_i * kg_i - lambda_j * kg_j

    def _one_end_predictor(
        mut self,
        mut local: List[BeamVector],
        predictor: BeamVector,
        end: Int,
        drift: Bool,
        tangent: Bool,
    ) -> BeamVector:
        var surface_force = self.committed_f if drift else self._project(predictor, end, 1)
        var direction = self._single_direction(local, predictor, surface_force, end)
        var multiplier = direction[3]
        if tangent and drift and not self.split_step and multiplier >= 0.0 and direction[2] != 0.0:
            for i in range(6):
                local[i] -= (direction[1][i] / direction[2]) * direction[1]
        multiplier = max(0.0, multiplier)
        self._evolve_end(end, surface_force, direction[0], multiplier)
        return predictor - multiplier * direction[1] if self.split_step else predictor

    def _global(self, var f: BeamVector) -> BeamVector:
        for end in range(0, 6, 3):
            var x = self.c * f[end] - self.s * f[end + 1]
            f[end + 1] = self.s * f[end] + self.c * f[end + 1]
            f[end] = x
        return f

    def _peak_natural_rotation(self) -> Float64:
        var dx = self.trial_u[3] - self.trial_u[0]
        var dy = self.trial_u[4] - self.trial_u[1]
        var axial = self.c * dx + self.s * dy
        var shear = self.c * dy - self.s * dx
        var chord = atan(shear / (self.length + axial))
        var a = chord - self.trial_u[2]
        var b = chord - self.trial_u[5]
        return b if abs(b) > abs(a) else a

    def evaluate(mut self, u: List[Float64], tangent: Bool, mut k: List[Float64]) -> List[Float64]:
        for i in range(6):
            self.trial_u[i] = u[i]
        var du = self.trial_u - self.committed_u
        var dx = du[3] - du[0]
        var dy = du[4] - du[1]
        var axial = self.c * dx + self.s * dy
        var shear = self.c * dy - self.s * dx
        var rotation = atan(shear / (self.length + axial))
        var natural = BeamVector(0.0)
        natural[2] = du[2] - rotation
        natural[3] = axial + (axial * axial + shear * shear) / (2.0 * self.length)
        natural[5] = du[5] - rotation
        self.trial_natural = self.committed_natural + natural
        for i in range(2):
            self.end_points[i].scale = self.end_points[i].committed_scale
            self.end_points[i].shift = self.end_points[i].committed_shift
        var local = self._stiffness()
        self.trial_f = self.committed_f
        for i in range(6):
            self.trial_f[i] += (local[i] * natural).reduce_add()
        var yield_i = self._location_at(self.trial_f, 0) >= 0
        var yield_j = self._location_at(self.trial_f, 3) >= 0
        if yield_i or yield_j:
            var drift_i = yield_i and self._location_at(self.committed_f, 0) == 0
            var drift_j = yield_j and self._location_at(self.committed_f, 3) == 0
            if yield_i and yield_j:
                if drift_i != drift_j:
                    self.split_step = True
                    self.trial_f = self._split(local, self.trial_f, 3 if drift_i else 0)
                else:
                    self.trial_f = self._two_end_predictor(local, self.trial_f, drift_i, tangent)
            else:
                self.trial_f = self._one_end_predictor(
                    local,
                    self.trial_f,
                    0 if yield_i else 3,
                    drift_i or drift_j,
                    tangent,
                )
            if yield_i:
                self.trial_f = self._project(
                    self.trial_f, 0, 1 if self._location_at(self.trial_f, 0) == 1 else 3
                )
            if yield_j:
                self.trial_f = self._project(
                    self.trial_f, 3, 1 if self._location_at(self.trial_f, 3) == 1 else 3
                )
            self.trial_f = self._balance(self.trial_f, yield_i, yield_j)
        if abs(self.trial_f[0]) < 1.0e-8 and abs(self.trial_f[3]) < 1.0e-8:
            self.trial_f[0] = 0.0
            self.trial_f[3] = 0.0
        # Assembly at the committed displacement can run after the beam frame
        # rotates. Treat only trial displacement increments as a cyclic update.
        if self.cycle and du.ne(0.0).reduce_or():
            var rotation_peak = self._peak_natural_rotation()
            self.cycle.value().update(self.trial_f[4], rotation_peak, yield_i or yield_j)
        if tangent:
            for j in range(6):
                var unit = BeamVector(0.0)
                unit[j] = 1.0
                for end in range(0, 6, 3):
                    var x = self.c * unit[end] + self.s * unit[end + 1]
                    unit[end + 1] = -self.s * unit[end] + self.c * unit[end + 1]
                    unit[end] = x
                var column = BeamVector(0.0)
                for i in range(6):
                    column[i] = (local[i] * unit).reduce_add()
                column = self._global(column)
                for i in range(6):
                    k[6 * i + j] = column[i]
        return self.force(False)

    def force(self, committed: Bool) -> List[Float64]:
        var f = self._global(self.committed_f if committed else self.trial_f)
        return [f[0], f[1], f[2], f[3], f[4], f[5]]

    def commit(mut self):
        self.split_step = False
        self.committed_u = self.trial_u
        self.committed_natural = self.trial_natural
        self.committed_f = self.trial_f
        self.end_points[0].commit_surface_force(
            self.props.end_i, SurfacePoint(-self.trial_f[0], -self.trial_f[2])
        )
        self.end_points[1].commit_surface_force(
            self.props.end_j, SurfacePoint(self.trial_f[3], self.trial_f[5])
        )
        var x = self.dx + self.committed_u[3] - self.committed_u[0]
        var y = self.dy + self.committed_u[4] - self.committed_u[1]
        self.length = sqrt(x * x + y * y)
        self.c = x / self.length
        self.s = y / self.length
        if self.cycle:
            var plastic = 0.0
            for end in self.end_points:
                plastic += abs(end.plastic[0 if end.positive_x else 1])
            var rotation_peak = self._peak_natural_rotation()
            self.cycle.value().commit(plastic, rotation_peak)
            _ = self.cycle.value().stiffness_factor()

    def revert(mut self):
        self.split_step = False
        self.trial_u = self.committed_u
        self.trial_natural = self.committed_natural
        self.trial_f = self.committed_f
