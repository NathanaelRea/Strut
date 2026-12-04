from std.collections import Array, List
from std.math import sqrt
from elements.beam_contact2d import ContactDofs, ContactVector, Point2d, _dot
from materials.contact_material2d import ContactMaterial2D


struct SimpleContact2D(Movable):
    var dofs: ContactDofs
    var primary_a: Point2d
    var primary_b: Point2d
    var secondary: Point2d
    var direction: Point2d
    var normal: Point2d
    var length: Float64
    var gap_tol: Float64
    var force_tol: Float64
    var gap: Float64
    var trial_xi: Float64
    var committed_xi: Float64
    var multiplier: Float64
    var active: Bool
    var releasing: Bool
    var material: ContactMaterial2D

    def __init__(
        out self,
        var dofs: ContactDofs,
        a: Point2d,
        b: Point2d,
        s: Point2d,
        gap_tol: Float64,
        force_tol: Float64,
        properties: Array[Float64, 4],
    ):
        self.dofs = dofs^
        self.primary_a = a
        self.primary_b = b
        self.secondary = s
        var chord = b - a
        self.length = sqrt(_dot(chord, chord))
        self.direction = chord / self.length
        self.normal = Point2d(-self.direction[1], self.direction[0])
        self.gap_tol = gap_tol
        self.force_tol = force_tol
        self.gap = 0.0
        self.committed_xi = _dot(2.0 * s - a - b, self.direction) / self.length
        self.trial_xi = self.committed_xi
        self.multiplier = 0.0
        self.active = True
        self.releasing = False
        self.material = ContactMaterial2D(
            properties[0], properties[1], self.length * properties[2], self.length * properties[3]
        )

    def evaluate(
        mut self,
        u: List[Float64],
        friction: Bool,
        form_tangent: Bool,
        mut tangent: List[Float64],
    ) -> ContactVector:
        var a = self.primary_a + Point2d(u[self.dofs[0]], u[self.dofs[1]])
        var b = self.primary_b + Point2d(u[self.dofs[2]], u[self.dofs[3]])
        var s = self.secondary + Point2d(u[self.dofs[4]], u[self.dofs[5]])
        var w1 = 0.5 * (1.0 - self.committed_xi)
        var w2 = 0.5 * (1.0 + self.committed_xi)
        self.gap = _dot(s - w1 * a - w2 * b, self.normal)
        self.trial_xi = _dot(2.0 * s - a - b, self.direction) / self.length
        self.multiplier = u[self.dofs[6]]
        var force = ContactVector(fill=0.0)
        if form_tangent:
            tangent.resize(64, 0.0)
            tangent[63] = 1.0
        if self.active:
            var slip = 0.5 * (self.trial_xi - self.committed_xi) * self.length
            self.material.evaluate(slip, self.multiplier, friction)
            var weights = [-w1, -w2, 1.0]
            var b_normal = Array[Float64, 6](fill=0.0)
            var b_shear = Array[Float64, 6](fill=0.0)
            for j in range(3):
                for d in range(2):
                    b_normal[2 * j + d] = weights[j] * self.normal[d]
                    b_shear[2 * j + d] = weights[j] * self.direction[d]
            for i in range(6):
                force[i] = -self.multiplier * b_normal[i] + self.material.shear_force * b_shear[i]
                if form_tangent:
                    tangent[8 * i + 6] = -b_normal[i] + self.material.normal_coupling * b_shear[i]
                    tangent[48 + i] = -b_normal[i]
                    for j in range(6):
                        tangent[8 * i + j] = self.material.shear_tangent * b_shear[i] * b_shear[j]
            force[6] = -self.gap
        else:
            if self.releasing:
                self.material.evaluate(0.0, self.multiplier, friction)
            if form_tangent:
                tangent[54] = 1.0
            force[6] = self.multiplier
        return force^

    def commit(mut self, friction: Bool):
        self.committed_xi = self.trial_xi
        var tension = min(
            self.material.tension, self.material.cohesion / self.material.friction
        ) if (friction and self.material.friction != 0.0) else 0.0
        self.releasing = (
            abs(self.committed_xi) > 1.0 or self.multiplier <= -tension - self.force_tol
        )
        self.active = self.gap < self.gap_tol and not self.releasing
        self.material.commit()

    def secondary_force(self) -> List[Float64]:
        var force = (
            self.material.normal_force * self.normal + self.material.shear_force * self.direction
        )
        return [force[0], force[1]]

    def friction_force(self) -> List[Float64]:
        return [
            self.material.shear_force * self.direction[0],
            self.material.shear_force * self.direction[1],
        ]

    def contact_force(self) -> List[Float64]:
        return [self.material.normal_force, self.material.shear_force]
