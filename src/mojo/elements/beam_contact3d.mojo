from std.math import asin, cos, sin, sqrt
from materials.contact_material3d import (
    ContactMaterial3D,
    ContactMetric,
    ContactSlip,
    inverse_metric,
)

comptime BeamContactPoint = SIMD[DType.float64, 4]
comptime BeamContactAxes = Array[BeamContactPoint, 3]
comptime BeamContactDofs = Array[Int, 18]
comptime BeamContactVector = Array[Float64, 18]
comptime _Shapes = SIMD[DType.float64, 4]


def _dot(a: BeamContactPoint, b: BeamContactPoint) -> Float64:
    return (a * b).reduce_add()


def _cross(a: BeamContactPoint, b: BeamContactPoint) -> BeamContactPoint:
    return BeamContactPoint(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def _rotate(axis: BeamContactPoint, rotation: BeamContactPoint) -> BeamContactPoint:
    var squared = _dot(rotation, rotation)
    var theta = sqrt(squared)
    var a = sin(theta) / theta if theta > 0.005 else 1.0 - squared / 6.0 + squared * squared / 120.0
    var b = (1.0 - cos(theta)) / squared if theta > 0.1 else (
        0.5
        + squared
        * (-1.0 / 24.0 + squared * (1.0 / 720.0 + squared * (-1.0 / 40320.0 + squared / 3628800.0)))
    )
    return cos(theta) * axis + a * _cross(rotation, axis) + b * _dot(rotation, axis) * rotation


def _shape(x: Float64, length: Float64) -> _Shapes:
    var square = x * x
    var cube = x * square
    var first = 1.0 - 3.0 * square + 2.0 * cube
    return _Shapes(first, length * (x - 2.0 * square + cube), 1.0 - first, length * (cube - square))


def _derivative(x: Float64) -> _Shapes:
    var first = -6.0 * x + 6.0 * x * x
    return _Shapes(first, 1.0 - 4.0 * x + 3.0 * x * x, -first, -2.0 * x + 3.0 * x * x)


def _curvature(x: Float64) -> _Shapes:
    return _Shapes(-6.0 + 12.0 * x, -4.0 + 6.0 * x, 6.0 - 12.0 * x, -2.0 + 6.0 * x)


def _gather(u: List[Float64], dofs: BeamContactDofs, index: Int) -> BeamContactPoint:
    return BeamContactPoint(u[dofs[index]], u[dofs[index + 1]], u[dofs[index + 2]], 0.0)


struct BeamContact3D(Copyable, Movable):
    var dofs: BeamContactDofs
    var penalty: Optional[Float64]
    var radius: Float64
    var gap_tol: Float64
    var force_tol: Float64
    var length: Float64
    var initial: BeamContactAxes
    var positions: BeamContactAxes
    var frame_a: BeamContactAxes
    var frame_b: BeamContactAxes
    var projected_frame: BeamContactAxes
    var committed: Array[BeamContactPoint, 4]
    var trial: Array[BeamContactPoint, 4]
    var xi: Float64
    var shape: _Shapes
    var normal: BeamContactPoint
    var radial: BeamContactPoint
    var surface_1: BeamContactPoint
    var surface_2: BeamContactPoint
    var metric: ContactMetric
    var phi_columns: Array[BeamContactPoint, 12]
    var normal_gradient: BeamContactVector
    var slip_gradient: Array[ContactSlip, 15]
    var material: ContactMaterial3D
    var active: Bool
    var was_active: Bool
    var releasing: Bool
    var release_trial: Bool
    var gap: Float64
    var slip: ContactSlip
    var last_force: BeamContactVector

    def __init__(
        out self,
        dofs: BeamContactDofs,
        initial: BeamContactAxes,
        axes: BeamContactAxes,
        radius: Float64,
        gap_tol: Float64,
        force_tol: Float64,
        initially_active: Bool,
        parameters: Array[Float64, 4],
        penalty: Optional[Float64],
    ):
        self.dofs = dofs.copy()
        self.penalty = penalty
        self.radius = radius
        self.gap_tol = gap_tol
        self.force_tol = force_tol
        self.initial = initial.copy()
        self.positions = initial.copy()
        self.frame_a = axes.copy()
        self.frame_b = axes.copy()
        self.projected_frame = axes.copy()
        self.committed = Array[BeamContactPoint, 4](fill=BeamContactPoint(0.0))
        self.trial = self.committed.copy()
        var chord = initial[1] - initial[0]
        self.length = sqrt(_dot(chord, chord))
        self.xi = _dot(initial[1] - initial[2], chord) / _dot(chord, chord)
        self.shape = _Shapes(0.0)
        self.normal = BeamContactPoint(0.0)
        self.radial = BeamContactPoint(0.0)
        self.surface_1 = BeamContactPoint(0.0)
        self.surface_2 = BeamContactPoint(0.0)
        self.metric = ContactMetric(0.0)
        self.phi_columns = Array[BeamContactPoint, 12](fill=BeamContactPoint(0.0))
        self.normal_gradient = BeamContactVector(fill=0.0)
        self.slip_gradient = Array[ContactSlip, 15](fill=ContactSlip(0.0))
        self.material = ContactMaterial3D(
            parameters[0], parameters[1], parameters[2], parameters[3]
        )
        self.active = initially_active
        self.was_active = initially_active
        self.releasing = False
        self.release_trial = False
        self.gap = 0.0
        self.slip = ContactSlip(0.0)
        self.last_force = BeamContactVector(fill=0.0)
        self._project()
        self.active = initially_active and self._in_bounds()

    def _in_bounds(self) -> Bool:
        return self.xi > 0.0 and self.xi < 1.0

    def _curve(self, shape: _Shapes, a: BeamContactPoint, b: BeamContactPoint) -> BeamContactPoint:
        return (
            shape[0] * self.positions[0]
            + shape[1] * a
            + shape[2] * self.positions[1]
            + shape[3] * b
        )

    def _curve_derivative(self, derivative: _Shapes) -> BeamContactPoint:
        return self._curve(
            derivative * _Shapes(1.0, self.length, 1.0, self.length),
            self.frame_a[0],
            self.frame_b[0],
        )

    def _project(mut self):
        var xi = self.xi
        var tangent = BeamContactPoint(0.0)
        var offset = BeamContactPoint(0.0)
        var projection_tol = 1.0e-10 if self.penalty else self.gap_tol
        for i in range(51):
            self.shape = _shape(xi, self.length)
            offset = self.positions[2] - self._curve(self.shape, self.frame_a[0], self.frame_b[0])
            tangent = self._curve_derivative(_derivative(xi))
            var residual = _dot(offset, tangent)
            if abs(residual / self.length) <= projection_tol or i == 50:
                break
            var curvature = self._curve_derivative(_curvature(xi))
            xi -= residual / (_dot(offset, curvature) - _dot(tangent, tangent))
        self.xi = xi
        self.normal = offset / sqrt(_dot(offset, offset))
        var norm = sqrt(_dot(tangent, tangent))
        var c1 = tangent / norm
        var rotation = _cross(self.frame_a[0], c1)
        var end_b2 = _rotate(self.frame_a[1], _cross(self.frame_a[0], self.frame_b[0]))
        var twist = -asin(_dot(self.frame_b[2], end_b2))
        for i in range(3):
            self.projected_frame[i] = _rotate(_rotate(self.frame_a[i], rotation), xi * twist * c1)
        var c2 = self.projected_frame[1]
        var c3 = self.projected_frame[2]
        var rho2 = self.radius * _dot(self.normal, c2)
        var rho3 = self.radius * _dot(self.normal, c3)
        self.radial = rho2 * c2 + rho3 * c3
        var curvature = self._curve_derivative(_curvature(xi))
        var dc1 = (curvature - _dot(c1, curvature) * c1) / norm
        var g1 = (
            tangent
            + rho2 * (-_dot(dc1, c2) * c1 + twist * c3)
            + rho3 * (-_dot(dc1, c3) * c1 - twist * c2)
        )
        var g2 = -rho3 * c2 + rho2 * c3
        var off_diagonal = _dot(g1, g2)
        self.metric = ContactMetric(_dot(g1, g1), off_diagonal, off_diagonal, _dot(g2, g2))
        var inv = inverse_metric(self.metric)
        self.surface_1 = inv[0] * g1 + inv[1] * g2
        self.surface_2 = inv[2] * g1 + inv[3] * g2
        self._compute_gradients()

    def _compute_gradients(mut self):
        var derivatives = _derivative(self.xi)
        var c1 = self.projected_frame[0]
        var c2 = self.projected_frame[1]
        var c3 = self.projected_frame[2]
        for i in range(15):
            var axis = i % 3
            var unit = BeamContactPoint(0.0)
            unit[axis] = 1.0
            var center = unit
            var phi = BeamContactPoint(0.0)
            if i < 12:
                var end = i // 6
                var frame = self.frame_a.copy() if end == 0 else self.frame_b.copy()
                var k = 2 * end
                if i % 6 < 3:
                    center = -self.shape[k] * unit
                    phi = derivatives[k] / self.length * (frame[1][axis] * c3 - frame[2][axis] * c2)
                else:
                    var linear = 1.0 - self.xi if end == 0 else self.xi
                    center = -self.shape[k + 1] * _cross(unit, frame[0])
                    phi = linear * frame[0][axis] * c1 + derivatives[k + 1] * (
                        frame[1][axis] * c2 + frame[2][axis] * c3
                    )
                self.phi_columns[i] = phi
            self.normal_gradient[i] = -_dot(self.normal, center)
            var surface = center - _cross(phi, self.radial)
            self.slip_gradient[i] = ContactSlip(
                _dot(self.surface_1, surface), _dot(self.surface_2, surface)
            )

    def evaluate(
        mut self,
        u: List[Float64],
        friction: Bool,
        form_tangent: Bool,
        mut tangent: List[Float64],
    ) -> BeamContactVector:
        self.trial[0] = _gather(u, self.dofs, 0)
        self.trial[1] = _gather(u, self.dofs, 3)
        self.trial[2] = _gather(u, self.dofs, 6)
        self.trial[3] = _gather(u, self.dofs, 9)
        self.positions[0] = self.initial[0] + self.trial[0]
        self.positions[1] = self.initial[1] + self.trial[2]
        self.positions[2] = self.initial[2] + _gather(u, self.dofs, 12)
        var da = self.trial[1] - self.committed[1]
        var db = self.trial[3] - self.committed[3]
        var a = self.frame_a[0] + _cross(da, self.frame_a[0])
        var b = self.frame_b[0] + _cross(db, self.frame_b[0])
        var offset = self.positions[2] - self._curve(self.shape, a, b)
        self.gap = _dot(self.normal, offset) - self.radius
        var multiplier: Float64
        var count = 18
        if self.penalty:
            count = 15
            self.active = self.gap < self.gap_tol and self._in_bounds()
            if not self.active:
                self.gap = 0.0
            multiplier = -self.penalty.value() * self.gap if self.was_active else 0.0
        else:
            multiplier = u[self.dofs[15]]
            self.release_trial = multiplier <= -self.force_tol
        if self.active:
            var phi = BeamContactPoint(0.0)
            for i in range(12):
                phi += self.phi_columns[i] * (
                    self.trial[i // 3][i % 3] - self.committed[i // 3][i % 3]
                )
            var slip = offset - self.radial - _cross(phi, self.radial)
            self.slip = ContactSlip(_dot(self.surface_1, slip), _dot(self.surface_2, slip))
            self.material.evaluate(self.slip, multiplier, self.metric, friction)
        elif self.penalty or self.releasing:
            self.slip = ContactSlip(0.0)
            self.material.evaluate(self.slip, multiplier, self.metric, friction)
        var force = BeamContactVector(fill=0.0)
        if form_tangent:
            tangent.resize(count * count, 0.0)
            for i in range(count * count):
                tangent[i] = 0.0
        if self.active:
            for i in range(15):
                var si = self.slip_gradient[i]
                var ni = self.normal_gradient[i]
                force[i] = multiplier * ni + (si * self.material.shear_force).reduce_add()
                if form_tangent:
                    var k = self.material.shear_tangent
                    var a = si[0] * k[0] + si[1] * k[2]
                    var b = si[0] * k[1] + si[1] * k[3]
                    var coupling = (si * self.material.normal_coupling).reduce_add()
                    for j in range(15):
                        var sj = self.slip_gradient[j]
                        var value = a * sj[0] + b * sj[1]
                        if self.penalty:
                            value += (
                                self.penalty.value() * (ni + coupling) * self.normal_gradient[j]
                            )
                        tangent[count * i + j] = value
                    if not self.penalty:
                        tangent[count * i + 15] = ni + coupling
                        tangent[count * 15 + i] = ni
        if not self.penalty:
            force[15] = -self.gap if self.active else multiplier
            if form_tangent:
                tangent[15 * count + 15] = 0.0 if self.active else 1.0
                tangent[16 * count + 16] = 1.0
                tangent[17 * count + 17] = 1.0
        self.last_force = force.copy()
        return force^

    def commit(mut self):
        var da = self.trial[1] - self.committed[1]
        var db = self.trial[3] - self.committed[3]
        for i in range(3):
            self.frame_a[i] = _rotate(self.frame_a[i], da)
            self.frame_b[i] = _rotate(self.frame_b[i], db)
        self.committed = self.trial.copy()
        self._project()
        self.was_active = self.gap < self.gap_tol
        self.releasing = not self.penalty and (self.release_trial or not self._in_bounds())
        self.active = self.was_active and self._in_bounds() and not self.releasing
        self.material.commit()

    def response(self, kind: String) -> List[Float64]:
        if kind == "slip":
            return [self.slip[0], self.slip[1]]
        if kind in ["forcescalar", "forcescalars"]:
            return [
                self.material.normal_force,
                self.material.shear_force[0],
                self.material.shear_force[1],
            ]
        if kind in ["frictionforce", "frictionforces"]:
            var f = (
                self.material.shear_force[0] * self.surface_1
                + self.material.shear_force[1] * self.surface_2
            )
            return [f[0], f[1], f[2]]
        if kind in ["force", "forces"]:
            var i = 9 if self.penalty else 12
            return [-self.last_force[i], -self.last_force[i + 1], -self.last_force[i + 2]]
        var force: List[Float64] = []
        var first = 0
        var count = 3
        if kind in ["primarymoment", "primarymoments", "mastermoment", "mastermoments"]:
            first = 3
        elif kind in ["primaryreaction", "primaryreactions", "masterreaction", "masterreactions"]:
            count = 6
        elif kind not in ["primaryforce", "primaryforces", "masterforce", "masterforces"]:
            return force^
        for end in range(2):
            for i in range(count):
                force.append(-self.last_force[6 * end + first + i])
        return force^
