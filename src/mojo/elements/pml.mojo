from std.collections import Array, List
from std.math import log10, pow
from std.utils import StaticTuple

from elements.pml_3d import PML3DProperties, PMLHistoryProperties, form_pml_3d
from elements.pml_condensed_2d import form_pml_condensed_2d
from elements.continuum import ContinuumVector, _point, _zeros


comptime PMLProperties = StaticTuple[Float64, 11]


struct PMLElement(Copyable, Movable):
    var element: Int
    var dofs: Int
    var stiffness: List[Float64]
    var mass: List[Float64]
    var damping: List[Float64]
    var integral: List[Float64]
    var double_integral: List[Float64]
    var history: PMLHistoryProperties
    var previous_integral: List[Float64]
    var pending_integral: List[Float64]
    var pending_double_integral: List[Float64]
    var previous_displacement: List[Float64]
    var integral_scale: Float64
    var double_integral_scale: Float64
    var tangent: List[Float64]
    var properties_3d: Optional[PML3DProperties]
    var points_3d: List[ContinuumVector]
    var material_3d: ContinuumVector

    def __init__(
        out self,
        element: Int,
        points: List[ContinuumVector],
        properties: PMLProperties,
        kind: String,
        history: PMLHistoryProperties = PMLHistoryProperties(fill=0.0),
        properties_3d: Optional[PML3DProperties] = None,
        material_3d: ContinuumVector = ContinuumVector(0.0),
    ):
        self.element = element
        var modes = 3 if kind == "PML2D_3" else (5 if kind == "PML2D_5" else 0)
        self.dofs = 8 + modes if modes > 0 else (72 if properties_3d else 20)
        self.history = properties_3d.value().history if properties_3d else history
        self.integral_scale = 0.0
        self.double_integral_scale = 0.0
        self.properties_3d = properties_3d
        self.points_3d = []
        self.material_3d = material_3d
        self.previous_integral = []
        self.pending_integral = []
        self.pending_double_integral = []
        self.previous_displacement = []
        self.integral = []
        self.double_integral = []
        self.tangent = []
        var size = self.dofs * self.dofs
        self.stiffness = _zeros(size)
        self.mass = _zeros(size)
        self.damping = _zeros(size)
        if properties_3d or kind == "PML2DVISCOUS":
            self.integral = _zeros(size)
            self.previous_integral = _zeros(self.dofs)
            self.pending_integral = _zeros(self.dofs)
            self.previous_displacement = _zeros(self.dofs)
        if properties_3d:
            self.points_3d = points.copy()
            self.double_integral = _zeros(size)
            self.pending_double_integral = _zeros(self.dofs)
            self.configure_3d_rayleigh(0.0, 0.0)
        elif modes > 0:
            form_pml_condensed_2d(
                points, properties, modes, self.stiffness, self.mass, self.damping
            )
        else:
            self._form_2d(points, properties, kind == "PML2D_12")
        self.form_tangent(0.0)

    def configure_3d_rayleigh(mut self, mass: Float64, stiffness: Float64):
        if not self.properties_3d:
            return
        var size = self.dofs * self.dofs
        self.stiffness = _zeros(size)
        self.mass = _zeros(size)
        self.damping = _zeros(size)
        self.integral = _zeros(size)
        self.double_integral = _zeros(size)
        form_pml_3d(
            self.points_3d,
            self.properties_3d.value(),
            self.material_3d[0],
            self.material_3d[1],
            self.material_3d[2],
            mass,
            stiffness,
            self.stiffness,
            self.mass,
            self.damping,
            self.integral,
            self.double_integral,
        )

    def form_tangent(mut self, dt: Float64):
        self.tangent = self.stiffness.copy()
        if self.properties_3d:
            var first = self.history[0] * dt / self.history[1]
            var second = self.history[3] * dt * dt / self.history[1]
            for i in range(len(self.tangent)):
                self.tangent[i] += first * self.integral[i] + second * self.double_integral[i]

    def begin_step(
        mut self,
        dt: Float64,
        beta: Float64,
        u: List[Float64],
        v: List[Float64],
        a: List[Float64],
        dofs: List[Int],
        offset: Int,
    ):
        if len(self.integral) == 0:
            return
        var dt2 = dt * dt
        var dt3 = dt2 * dt
        var eta = self.history[0]
        var keisi = self.history[3]
        self.integral_scale = eta * dt / beta
        # The reference stores this trial-acceleration coefficient in an int.
        var c5 = Float64(Int(dt3 * dt * keisi))
        self.double_integral_scale = c5 / (beta * dt2)
        for i in range(self.dofs):
            var d = dofs[offset + i]
            self.previous_displacement[i] = u[d]
            var a_const = -v[d] / (beta * dt) - (0.5 / beta - 1.0) * a[d]
            self.pending_integral[i] = (
                self.previous_integral[i]
                + dt * u[d]
                + 0.5 * dt2 * v[d]
                + dt3 * ((1.0 / 6.0 - eta) * a[d] + eta * a_const)
            )
            if self.properties_3d:
                self.pending_double_integral[i] = (
                    dt * self.previous_integral[i]
                    + 0.5 * dt2 * u[d]
                    + dt3 * v[d] / 6.0
                    + dt3 * dt * (1.0 / 24.0 - keisi) * a[d]
                    + c5 * a_const
                )

    def commit_step(mut self, u: List[Float64], dofs: List[Int], offset: Int):
        if len(self.integral) == 0:
            return
        for j in range(self.dofs):
            self.previous_integral[j] = self.pending_integral[j] + self.integral_scale * (
                u[dofs[offset + j]] - self.previous_displacement[j]
            )

    def force(
        self, u: List[Float64], dofs: List[Int], offset: Int, history: Bool = False
    ) -> List[Float64]:
        var values = _zeros(self.dofs)
        var first: List[Float64] = []
        if history and len(self.integral) > 0:
            first = self.pending_integral.copy()
            for j in range(self.dofs):
                first[j] += self.integral_scale * (
                    u[dofs[offset + j]] - self.previous_displacement[j]
                )
        for i in range(self.dofs):
            for j in range(self.dofs):
                var slot = self.dofs * i + j
                values[i] += self.stiffness[slot] * u[dofs[offset + j]]
                if len(first) > 0:
                    values[i] += self.integral[slot] * first[j]
                    if self.properties_3d:
                        var second = self.pending_double_integral[
                            j
                        ] + self.double_integral_scale * (
                            u[dofs[offset + j]] - self.previous_displacement[j]
                        )
                        values[i] += self.double_integral[slot] * second
        return values^

    def _form_2d(mut self, points: List[ContinuumVector], p: PMLProperties, relocated: Bool):
        var young = p[0]
        var nu = p[1]
        var rho = p[2]
        var regular = Int(p[3]) == 1
        var thickness = p[4]
        var exponent = p[5]
        var alpha = 0.5 * (exponent + 1.0) * log10(1.0 / p[6])
        # The reference overrides the material pressure-wave speed with 750.
        var beta = alpha * 750.0 / thickness
        var bare_alpha = p[9]
        var bare_beta = p[10]
        var shear = young / (2.0 * (1.0 + nu))
        var lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        var constrained = lam + 2.0 * shear
        var compliance = 1.0 / (4.0 * shear * (lam + shear))
        var diagonal = constrained * compliance
        var off_diagonal = -lam * compliance

        var gauss: Array[Float64, 3] = [-0.774596669241483, 0.0, 0.774596669241483]
        var weights: Array[Float64, 3] = [0.555555555555556, 0.888888888888889, 0.555555555555556]
        var axes: Array[Int, 3] = [0, 1, 2]
        for gy in range(3):
            for gx in range(3):
                var point = _point(points, axes, 2, gauss[gx], gauss[gy], 0.0, 1.0)
                var weight = weights[gx] * weights[gy] * point.determinant
                var x = 0.0
                var y = 0.0
                for n in range(4):
                    x += point.shape[n][0] * points[n][0]
                    y += point.shape[n][0] * points[n][1]
                var active = x < -p[7] or x >= p[7] or y < -p[8]
                var depth_x = max(0.0, max(x - p[7], -p[7] - x)) / thickness
                var depth_y = max(0.0, -p[8] - y) / thickness
                var px = pow(depth_x, exponent)
                var py = pow(depth_y, exponent)
                var ax = 1.0 + alpha * px if active else 0.0
                var ay = 1.0 + alpha * py if active else 0.0
                var bx = beta * px if active else 0.0
                var by = beta * py if active else 0.0
                var a = ax * ay
                var b = ax * by + bx * ay
                var c = bx * by

                for i in range(4):
                    var ni = point.shape[i]
                    var ui = 2 * i if relocated else 5 * i
                    var si = 8 + 3 * i if relocated else 5 * i + 2
                    for j in range(4):
                        var nj = point.shape[j]
                        var uj = 2 * j if relocated else 5 * j
                        var sj = 8 + 3 * j if relocated else 5 * j + 2
                        var nn = ni[0] * nj[0] * weight
                        var m = rho * nn
                        var kxx = weight * (constrained * ni[1] * nj[1] + shear * ni[2] * nj[2])
                        var kyy = weight * (constrained * ni[2] * nj[2] + shear * ni[1] * nj[1])
                        var kxy = weight * (lam * ni[1] * nj[2] + shear * ni[2] * nj[1])
                        var kyx = weight * (lam * ni[2] * nj[1] + shear * ni[1] * nj[2])
                        var m_phys = (1.0 + a) * m if regular else a * m
                        var c_phys = (b + bare_alpha) * m if regular else (b + a * bare_alpha) * m
                        var k_phys = c * m if regular else (c + b * bare_alpha) * m
                        for d in range(2):
                            var slot = 20 * (ui + d) + uj + d
                            self.mass[slot] += m_phys
                            self.damping[slot] += c_phys
                            self.stiffness[slot] += k_phys
                            if not regular and len(self.integral) > 0:
                                self.integral[slot] += c * bare_alpha * m
                        if regular:
                            self.stiffness[20 * ui + uj] += kxx
                            self.stiffness[20 * ui + uj + 1] += kxy
                            self.stiffness[20 * (ui + 1) + uj] += kyx
                            self.stiffness[20 * (ui + 1) + uj + 1] += kyy
                            self.damping[20 * ui + uj] += bare_beta * kxx
                            self.damping[20 * ui + uj + 1] += bare_beta * kxy
                            self.damping[20 * (ui + 1) + uj] += bare_beta * kyx
                            self.damping[20 * (ui + 1) + uj + 1] += bare_beta * kyy

                        for k in range(3):
                            for l in range(3):
                                var compliance_value = 0.0
                                if k == l:
                                    compliance_value = diagonal if k < 2 else 1.0 / shear
                                elif k < 2 and l < 2:
                                    compliance_value = off_diagonal
                                var slot = 20 * (si + k) + sj + l
                                self.mass[slot] -= nn * a * compliance_value
                                self.damping[slot] -= nn * b * compliance_value
                                self.stiffness[slot] -= nn * c * compliance_value

                        for k in range(2):
                            for l in range(2):
                                var d = l + 1
                                var aux = k if k == l else 2
                                var other_a = ay if l == 0 else ax
                                var other_b = by if l == 0 else bx
                                var gradient = ni[d] * nj[0] * weight
                                var elastic = gradient * other_a
                                var stretch = gradient * other_b
                                var row = ui + k
                                var col = sj + aux
                                self.stiffness[20 * row + col] += stretch
                                self.stiffness[20 * col + row] += stretch
                                self.damping[20 * row + col] += elastic
                                self.damping[20 * col + row] += elastic
                                if not regular:
                                    self.mass[20 * row + col] += bare_beta * elastic
                                    self.damping[20 * row + col] += bare_beta * stretch
