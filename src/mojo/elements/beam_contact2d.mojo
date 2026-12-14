from std.collections import Array, List
from std.math import sqrt

from materials.contact_material2d import ContactMaterial2D

comptime ContactVector = Array[Float64, 10]
comptime ContactDofs = Array[Int, 10]
comptime Point2d = SIMD[DType.float64, 2]
comptime Shape = SIMD[DType.float64, 4]


def _dot(u: Point2d, v: Point2d) -> Float64:
    return u[0] * v[0] + u[1] * v[1]


def _perpendicular(u: Point2d) -> Point2d:
    return Point2d(-u[1], u[0])


def _norm(u: Point2d) -> Float64:
    return sqrt(_dot(u, u))


def _shape(x: Float64) -> Shape:
    return Shape(
        1.0 - 3.0 * x * x + 2.0 * x * x * x,
        x - 2.0 * x * x + x * x * x,
        3.0 * x * x - 2.0 * x * x * x,
        -x * x + x * x * x,
    )


def _shape_derivative(x: Float64) -> Shape:
    return Shape(
        -6.0 * x + 6.0 * x * x,
        1.0 - 4.0 * x + 3.0 * x * x,
        6.0 * x - 6.0 * x * x,
        -2.0 * x + 3.0 * x * x,
    )


def _shape_curvature(x: Float64) -> Shape:
    return Shape(-6.0 + 12.0 * x, -4.0 + 6.0 * x, 6.0 - 12.0 * x, -2.0 + 6.0 * x)


# Hermite beam centerline, with projection and contact frame advanced at commit.
struct BeamContact2D(ImplicitlyCopyable, Movable):
    var element: Int
    var dofs: ContactDofs
    var initial_a: Point2d
    var initial_b: Point2d
    var initial_secondary: Point2d
    var length: Float64
    var radius: Float64
    var penalty: Optional[Float64]
    var penalty_tension: Float64
    var gap_tol: Float64
    var force_tol: Float64
    var initially_in_contact: Bool
    var material: ContactMaterial2D
    var a: Point2d
    var b: Point2d
    var secondary: Point2d
    var a_tangent: Point2d
    var b_tangent: Point2d
    var a_rotation: Float64
    var b_rotation: Float64
    var trial_a_rotation: Float64
    var trial_b_rotation: Float64
    var xi: Float64
    var normal: Point2d
    var surface_tangent: Point2d
    var surface_offset: Float64
    var shape: Shape
    var derivative: Shape
    var normal_gradient: Array[Float64, 8]
    var slip_gradient: Array[Float64, 8]
    var gap: Float64
    var multiplier: Float64
    var active: Bool
    var releasing: Bool
    var last_force: ContactVector
    var removed: Bool
    var has_committed_trial: Bool
    var update_when_applying_load: Bool

    def __init__(out self, *, copy: Self):
        self.element = copy.element
        self.dofs = copy.dofs.copy()
        self.initial_a = copy.initial_a
        self.initial_b = copy.initial_b
        self.initial_secondary = copy.initial_secondary
        self.length = copy.length
        self.radius = copy.radius
        self.penalty = copy.penalty
        self.penalty_tension = copy.penalty_tension
        self.gap_tol = copy.gap_tol
        self.force_tol = copy.force_tol
        self.initially_in_contact = copy.initially_in_contact
        self.material = copy.material
        self.a = copy.a
        self.b = copy.b
        self.secondary = copy.secondary
        self.a_tangent = copy.a_tangent
        self.b_tangent = copy.b_tangent
        self.a_rotation = copy.a_rotation
        self.b_rotation = copy.b_rotation
        self.trial_a_rotation = copy.trial_a_rotation
        self.trial_b_rotation = copy.trial_b_rotation
        self.xi = copy.xi
        self.normal = copy.normal
        self.surface_tangent = copy.surface_tangent
        self.surface_offset = copy.surface_offset
        self.shape = copy.shape.copy()
        self.derivative = copy.derivative.copy()
        self.normal_gradient = copy.normal_gradient.copy()
        self.slip_gradient = copy.slip_gradient.copy()
        self.gap = copy.gap
        self.multiplier = copy.multiplier
        self.active = copy.active
        self.releasing = copy.releasing
        self.last_force = copy.last_force.copy()
        self.removed = copy.removed
        self.has_committed_trial = copy.has_committed_trial
        self.update_when_applying_load = copy.update_when_applying_load

    def __init__(
        out self,
        element: Int,
        dofs: ContactDofs,
        a: Point2d,
        b: Point2d,
        secondary: Point2d,
        width: Float64,
        gap_tol: Float64,
        force_tol: Float64,
        initially_in_contact: Bool,
        friction: Float64,
        stiffness: Float64,
        cohesion: Float64,
        tension: Float64,
        penalty: Optional[Float64] = None,
    ):
        self.element = element
        self.dofs = dofs.copy()
        self.initial_a = a
        self.initial_b = b
        self.initial_secondary = secondary
        self.a = a
        self.b = b
        self.secondary = secondary
        self.length = _norm(b - a)
        self.radius = width / 2.0
        self.penalty = penalty
        self.penalty_tension = 0.0
        self.gap_tol = gap_tol
        self.force_tol = force_tol
        self.initially_in_contact = initially_in_contact
        self.material = ContactMaterial2D(friction, stiffness, cohesion, tension)
        self.a_tangent = Point2d(0.0)
        self.b_tangent = Point2d(0.0)
        self.a_rotation = 0.0
        self.b_rotation = 0.0
        self.trial_a_rotation = 0.0
        self.trial_b_rotation = 0.0
        self.xi = 0.0
        self.normal = Point2d(0.0)
        self.surface_tangent = Point2d(0.0)
        self.surface_offset = 0.0
        self.shape = Shape(0.0)
        self.derivative = Shape(0.0)
        self.normal_gradient = Array[Float64, 8](fill=0.0)
        self.slip_gradient = Array[Float64, 8](fill=0.0)
        self.gap = 0.0
        self.multiplier = 0.0
        self.active = False
        self.releasing = False
        self.last_force = ContactVector(fill=0.0)
        self.removed = False
        self.has_committed_trial = False
        self.update_when_applying_load = False
        self.reset()
        self.penalty_tension *= self.length

    def _curve(self, shape: Shape, a_tangent: Point2d, b_tangent: Point2d) -> Point2d:
        return (
            self.a * shape[0]
            + a_tangent * self.length * shape[1]
            + self.b * shape[2]
            + b_tangent * self.length * shape[3]
        )

    def _update_projection(mut self):
        var xi = self.xi
        for _ in range(50):
            var offset = self.secondary - self._curve(_shape(xi), self.a_tangent, self.b_tangent)
            var tangent = self._curve(_shape_derivative(xi), self.a_tangent, self.b_tangent)
            var residual = _dot(offset, tangent)
            if abs(residual / self.length) <= self.gap_tol:
                break
            var curvature = self._curve(_shape_curvature(xi), self.a_tangent, self.b_tangent)
            xi -= residual / (_dot(offset, curvature) - _dot(tangent, tangent))
        self.xi = xi
        self.shape = _shape(xi)
        self.derivative = _shape_derivative(xi)
        var offset = self.secondary - self._curve(self.shape, self.a_tangent, self.b_tangent)
        self.normal = offset / _norm(offset)
        var tangent = self._curve(self.derivative, self.a_tangent, self.b_tangent)
        var curvature = self._curve(_shape_curvature(xi), self.a_tangent, self.b_tangent)
        var unit_tangent = tangent / _norm(tangent)
        var tangent_derivative = (1.0 / _norm(tangent)) * (
            curvature - _dot(unit_tangent, curvature) * unit_tangent
        )
        var transverse = _perpendicular(unit_tangent)
        self.surface_offset = self.radius * _dot(self.normal, transverse)
        var transverse_derivative = -_dot(tangent_derivative, transverse) * unit_tangent
        self.surface_tangent = tangent + self.surface_offset * transverse_derivative

        var a_perp = _perpendicular(self.a_tangent)
        var b_perp = _perpendicular(self.b_tangent)
        var slip_a = self.shape[0] + self.radius * self.derivative[0]
        var slip_b = self.shape[2] + self.radius * self.derivative[2]
        for i in range(2):
            self.normal_gradient[i] = -self.shape[0] * self.normal[i]
            self.normal_gradient[3 + i] = -self.shape[2] * self.normal[i]
            self.normal_gradient[6 + i] = self.normal[i]
            self.slip_gradient[i] = -self.surface_tangent[i] * slip_a
            self.slip_gradient[3 + i] = -self.surface_tangent[i] * slip_b
            self.slip_gradient[6 + i] = self.surface_tangent[i]
        self.normal_gradient[2] = -self.shape[1] * self.length * _dot(a_perp, self.normal)
        self.normal_gradient[5] = -self.shape[3] * self.length * _dot(b_perp, self.normal)
        self.slip_gradient[2] = (
            -_dot(a_perp, self.surface_tangent)
            * self.length
            * (self.shape[1] + self.radius * self.derivative[1])
        )
        self.slip_gradient[5] = (
            -_dot(b_perp, self.surface_tangent)
            * self.length
            * (self.shape[3] + self.radius * self.derivative[3])
        )

    def reset(mut self):
        self.has_committed_trial = False
        self.a = self.initial_a
        self.b = self.initial_b
        self.secondary = self.initial_secondary
        self.a_tangent = (self.b - self.a) / self.length
        self.b_tangent = self.a_tangent
        self.a_rotation = 0.0
        self.b_rotation = 0.0
        self.trial_a_rotation = 0.0
        self.trial_b_rotation = 0.0
        self.xi = _dot(self.b - self.secondary, self.b - self.a) / self.length
        self._update_projection()
        self.active = self.initially_in_contact and 0.0 < self.xi and self.xi < 1.0
        self.releasing = False
        self.material.reset()
        self.penalty_tension = self._tensile_limit(True) if self.material.friction != 0.0 else 0.0
        self.last_force = ContactVector(fill=0.0)

    def _tensile_limit(self, friction_enabled: Bool) -> Float64:
        if not friction_enabled:
            return 0.0
        if self.material.friction == 0.0:
            return self.material.tension
        return min(self.material.tension, self.material.cohesion / self.material.friction)

    def evaluate(
        mut self,
        u: List[Float64],
        friction_enabled: Bool,
        form_tangent: Bool,
        mut tangent: List[Float64],
        reuse_trial: Bool = False,
    ) -> ContactVector:
        var update_trial = (
            not reuse_trial
            or not self.has_committed_trial
            or self.update_when_applying_load
            or Bool(self.penalty)
        )
        var offset = Point2d(0.0)
        if update_trial:
            self.a = self.initial_a + Point2d(u[self.dofs[0]], u[self.dofs[1]])
            self.b = self.initial_b + Point2d(u[self.dofs[3]], u[self.dofs[4]])
            self.secondary = self.initial_secondary + Point2d(u[self.dofs[6]], u[self.dofs[7]])
            self.trial_a_rotation = u[self.dofs[2]]
            self.trial_b_rotation = u[self.dofs[5]]
            var a = self.a_tangent + (self.trial_a_rotation - self.a_rotation) * _perpendicular(
                self.a_tangent
            )
            var b = self.b_tangent + (self.trial_b_rotation - self.b_rotation) * _perpendicular(
                self.b_tangent
            )
            offset = self.secondary - self._curve(self.shape, a, b)
            self.gap = _dot(self.normal, offset) - self.radius

            if self.penalty:
                return self._evaluate_penalty(offset, friction_enabled, form_tangent, tangent)
            self.multiplier = u[self.dofs[8]]
        var force = ContactVector(fill=0.0)
        if form_tangent:
            tangent.resize(100, 0.0)
            tangent[99] = 1.0
        if self.active:
            if update_trial:
                var centerline_tangent = self._curve(
                    self.derivative, self.a_tangent, self.b_tangent
                )
                var slip = _dot(
                    self.surface_tangent,
                    offset - self.surface_offset * _perpendicular(centerline_tangent),
                )
                self.material.evaluate(slip, self.multiplier, friction_enabled)
            for i in range(8):
                force[i] = (
                    -self.multiplier * self.normal_gradient[i]
                    + self.material.shear_force * self.slip_gradient[i]
                )
                if form_tangent:
                    tangent[80 + i] = -self.normal_gradient[i]
                    tangent[10 * i + 8] = (
                        -self.normal_gradient[i]
                        + self.material.normal_coupling * self.slip_gradient[i]
                    )
                    for j in range(8):
                        tangent[10 * i + j] = (
                            self.slip_gradient[i]
                            * self.slip_gradient[j]
                            * self.material.shear_tangent
                        )
            force[8] = -self.gap
        else:
            if self.releasing and update_trial:
                self.material.evaluate(0.0, self.multiplier, friction_enabled)
            force[8] = self.multiplier
            if form_tangent:
                tangent[88] = 1.0
        self.last_force = force.copy()
        return force^

    def _evaluate_penalty(
        mut self,
        offset: Point2d,
        friction_enabled: Bool,
        form_tangent: Bool,
        mut tangent: List[Float64],
    ) -> ContactVector:
        var penalty = self.penalty.value()
        self.active = self.gap < 1.0e-6 * self.radius and 0.0 < self.xi and self.xi < 1.0
        self.multiplier = 0.0
        var slip = 0.0
        if self.active:
            var normal = -penalty * self.gap
            if normal >= -self.penalty_tension:
                self.multiplier = normal
            var centerline_tangent = self._curve(self.derivative, self.a_tangent, self.b_tangent)
            slip = _dot(
                self.surface_tangent,
                offset - self.surface_offset * _perpendicular(centerline_tangent),
            )
        # The trial update restores the material's original, unscaled strength.
        self.penalty_tension = self._tensile_limit(friction_enabled)
        self.material.evaluate(slip, self.multiplier, friction_enabled, self.penalty_tension)
        var force = ContactVector(fill=0.0)
        if form_tangent:
            tangent.resize(64, 0.0)
        if self.active:
            for i in range(8):
                var normal = self.normal_gradient[i]
                var tangential = self.slip_gradient[i]
                force[i] = -self.multiplier * normal + self.material.shear_force * tangential
                if form_tangent:
                    for j in range(8):
                        tangent[8 * i + j] = (
                            self.material.shear_tangent * tangential * self.slip_gradient[j]
                            - penalty
                            * (self.material.normal_coupling * tangential - normal)
                            * self.normal_gradient[j]
                        )
        elif form_tangent:
            for i in range(64):
                tangent[i] = 0.0
        self.last_force = force.copy()
        return force^

    def commit(mut self):
        self.has_committed_trial = True
        self.a_tangent += (self.trial_a_rotation - self.a_rotation) * _perpendicular(self.a_tangent)
        self.b_tangent += (self.trial_b_rotation - self.b_rotation) * _perpendicular(self.b_tangent)
        self.a_rotation = self.trial_a_rotation
        self.b_rotation = self.trial_b_rotation
        self._update_projection()
        if self.penalty:
            self.active = self.gap < 1.0e-6 * self.radius and 0.0 < self.xi and self.xi < 1.0
        else:
            self.releasing = self.multiplier <= -self.force_tol or self.xi <= 0.0 or self.xi >= 1.0
            self.active = self.gap < self.gap_tol and not self.releasing
        self.material.commit()

    def secondary_force(self) -> List[Float64]:
        return [-self.last_force[6], -self.last_force[7]]

    def friction_force(self) -> List[Float64]:
        return [
            self.material.shear_force * self.surface_tangent[0],
            self.material.shear_force * self.surface_tangent[1],
        ]

    def contact_force(self) -> List[Float64]:
        return [self.material.normal_force, self.material.shear_force]

    def primary_force(self) -> List[Float64]:
        var result: List[Float64] = []
        for i in range(6):
            result.append(-self.last_force[i])
        return result^
