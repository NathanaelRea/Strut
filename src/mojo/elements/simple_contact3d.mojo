from std.collections import Array, List
from std.math import sqrt
from std.os import abort
from materials.contact_material3d import (
    ContactMaterial3D,
    ContactSlip,
    ContactMetric,
    slip_dot,
    metric_times,
    metric_det,
    inverse_metric,
)

comptime _ContactPoint = SIMD[DType.float64, 4]
comptime _ContactCoordinates = Array[_ContactPoint, 5]


def _dot(a: _ContactPoint, b: _ContactPoint) -> Float64:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: _ContactPoint, b: _ContactPoint) -> _ContactPoint:
    return _ContactPoint(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def _shape(xi: ContactSlip) -> ContactMetric:
    var x = xi[0]
    var y = xi[1]
    return 0.25 * ContactMetric(
        (1.0 - x) * (1.0 - y),
        (1.0 + x) * (1.0 - y),
        (1.0 + x) * (1.0 + y),
        (1.0 - x) * (1.0 + y),
    )


def _surface_point(points: _ContactCoordinates, xi: ContactSlip) -> _ContactPoint:
    var weights = _shape(xi)
    return (
        weights[0] * points[0]
        + weights[1] * points[1]
        + weights[2] * points[2]
        + weights[3] * points[3]
    )


def _surface_base(
    points: _ContactCoordinates, xi: ContactSlip
) -> Tuple[_ContactPoint, _ContactPoint]:
    return (
        0.25 * ((1.0 - xi[1]) * (points[1] - points[0]) + (1.0 + xi[1]) * (points[2] - points[3])),
        0.25 * ((1.0 + xi[0]) * (points[2] - points[1]) + (1.0 - xi[0]) * (points[3] - points[0])),
    )


def _surface_metric(g1: _ContactPoint, g2: _ContactPoint) -> ContactMetric:
    var off_diag = _dot(g1, g2)
    return ContactMetric(_dot(g1, g1), off_diag, off_diag, _dot(g2, g2))


struct SimpleContact3D(Movable):
    var dofs: Array[Int, 18]
    var reference: _ContactCoordinates
    var points: _ContactCoordinates
    var gap_tol: Float64
    var force_tol: Float64
    var active: Bool
    var releasing: Bool
    var gap: Float64
    var multiplier: Float64
    var xi: ContactSlip
    var trial_xi: ContactSlip
    var basis1: _ContactPoint
    var basis2: _ContactPoint
    var normal: _ContactPoint
    var metric: ContactMetric
    var inverse: ContactMetric
    var material: ContactMaterial3D

    def __init__(
        out self,
        var dofs: Array[Int, 18],
        var points: _ContactCoordinates,
        gap_tol: Float64,
        force_tol: Float64,
        properties: Array[Float64, 4],
    ):
        self.dofs = dofs^
        self.reference = points.copy()
        self.points = points^
        self.gap_tol = gap_tol
        self.force_tol = force_tol
        self.active = False
        self.releasing = False
        self.gap = 0.0
        self.multiplier = 0.0
        self.xi = ContactSlip(0.0)
        self.trial_xi = ContactSlip(0.0)
        self.basis1 = _ContactPoint(0.0)
        self.basis2 = _ContactPoint(0.0)
        self.normal = _ContactPoint(0.0)
        self.metric = ContactMetric(0.0)
        self.inverse = ContactMetric(0.0)
        self.material = ContactMaterial3D(
            properties[0], properties[1], properties[2], properties[3]
        )
        self._project(ContactSlip(0.0))
        self.trial_xi = self.xi
        var area = 4.0 * sqrt(metric_det(self.metric))
        self.material.cohesion *= area
        self.material.tensile *= area

    def _project(mut self, start: ContactSlip):
        var xi = start
        var mixed = 0.25 * (self.points[0] - self.points[1] + self.points[2] - self.points[3])
        for i in range(100):
            var base = _surface_base(self.points, xi)
            var dg = self.points[4] - _surface_point(self.points, xi)
            var error = ContactSlip(_dot(dg, base[0]), _dot(dg, base[1]))
            var metric = _surface_metric(base[0], base[1])
            if metric_det(metric) <= 0.0:
                abort("SimpleContact3D requires a nonsingular surface")
            if sqrt(slip_dot(error, error)) <= self.gap_tol:
                self.xi = xi
                self.basis1 = base[0]
                self.basis2 = base[1]
                self.metric = metric
                self.inverse = inverse_metric(metric)
                var normal = _cross(base[0], base[1])
                self.normal = normal / sqrt(_dot(normal, normal))
                return
            var term = _dot(dg, mixed)
            metric[1] -= term
            metric[2] -= term
            xi += metric_times(inverse_metric(metric), error)
        abort("SimpleContact3D projection failed to converge")

    def evaluate(
        mut self,
        u: List[Float64],
        friction: Bool,
        form_tangent: Bool,
        mut tangent: List[Float64],
    ) -> List[Float64]:
        for j in range(5):
            self.points[j] = self.reference[j] + _ContactPoint(
                u[self.dofs[j * 3]],
                u[self.dofs[j * 3 + 1]],
                u[self.dofs[j * 3 + 2]],
                0.0,
            )
        self.multiplier = u[self.dofs[15]]
        var offset = self.points[4] - _surface_point(self.points, self.xi)
        self.gap = _dot(offset, self.normal)
        var slip = metric_times(
            self.inverse, ContactSlip(_dot(self.basis1, offset), _dot(self.basis2, offset))
        )
        self.trial_xi = self.xi + slip
        var force: List[Float64] = []
        force.resize(18, 0.0)
        if form_tangent:
            tangent.resize(324, 0.0)
            tangent[16 * 18 + 16] = 1.0
            tangent[17 * 18 + 17] = 1.0
        if not self.active:
            if self.releasing:
                self.material.evaluate(ContactSlip(0.0), self.multiplier, self.metric, friction)
            force[15] = self.material.normal_force
            if form_tangent:
                tangent[15 * 18 + 15] = 1.0
            return force^
        self.material.evaluate(slip, self.multiplier, self.metric, friction)
        force[15] = -self.gap
        if form_tangent:
            tangent[15 * 18 + 15] = -1.0e-10
        var shape = _shape(self.xi)
        var bn = Array[Float64, 15](fill=0.0)
        var bs = Array[ContactSlip, 15](fill=ContactSlip(0.0))
        for j in range(5):
            var weight = -shape[j] if j < 4 else 1.0
            for d in range(3):
                bn[3 * j + d] = weight * self.normal[d]
                bs[3 * j + d] = metric_times(
                    self.inverse,
                    weight * ContactSlip(self.basis1[d], self.basis2[d]),
                )
        for i in range(15):
            force[i] = -self.multiplier * bn[i] + slip_dot(self.material.shear_force, bs[i])
            if form_tangent:
                tangent[18 * i + 15] = -bn[i] + slip_dot(self.material.normal_coupling, bs[i])
                tangent[15 * 18 + i] = -bn[i]
                for j in range(15):
                    tangent[18 * i + j] = slip_dot(
                        bs[i], metric_times(self.material.shear_tangent, bs[j])
                    )
        return force^

    def commit(mut self, friction: Bool):
        var closing = self.gap < self.gap_tol
        self._project(self.trial_xi)
        var tension = self.material.tensile if friction else 0.0
        self.releasing = (
            abs(self.xi[0]) > 1.0
            or abs(self.xi[1]) > 1.0
            or self.multiplier <= -tension - self.force_tol
        )
        self.active = closing and not self.releasing
        self.material.commit()

    def response(self, kind: String) -> List[Float64]:
        if kind == "forcescalar":
            return [
                self.material.normal_force,
                self.material.shear_force[0],
                self.material.shear_force[1],
            ]
        var coeff = metric_times(self.inverse, self.material.shear_force)
        var force = coeff[0] * self.basis1 + coeff[1] * self.basis2
        if kind == "force":
            force += self.material.normal_force * self.normal
        return [force[0], force[1], force[2]]
