from std.collections import List
from std.math import abs, sqrt

from elements.zero_length_contact import ContactNodeDofs, ContactPoint3D, ZeroLengthContactVector


comptime _Rotation = Array[ContactPoint3D, 3]
comptime _MaterialTangent = Array[Float64, 9]
comptime _EPSILON: Float64 = 2.220446049250313e-16


def _dot(a: ContactPoint3D, b: ContactPoint3D) -> Float64:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _normalize(a: ContactPoint3D) -> ContactPoint3D:
    return a / sqrt(_dot(a, a))


def _cross(a: ContactPoint3D, b: ContactPoint3D) -> ContactPoint3D:
    return ContactPoint3D(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


@fieldwise_init
struct ASDContactPoint(ImplicitlyCopyable, Movable):
    var strain: ContactPoint3D
    var stress: ContactPoint3D
    var plastic_slip: Float64
    var excess_shear: Float64
    var residual_shear: Float64
    var in_compression: Float64
    var shear_scale: Float64


struct ASDZeroLengthContact(Copyable, Movable):
    var dofs: ContactNodeDofs
    var ndm: Int
    var first_ndf: Int
    var size: Int
    var rotation: _Rotation
    var initial_gap: ContactPoint3D
    var kn: Float64
    var kt: Float64
    var friction: Float64
    var implex: Bool
    var committed: ASDContactPoint
    var trial: ASDContactPoint
    var predictor_stress: ContactPoint3D
    var older_excess_shear: Float64
    var older_residual_shear: Float64

    def __init__(
        out self,
        var dofs: ContactNodeDofs,
        ndm: Int,
        first_ndf: Int,
        size: Int,
        normal: ContactPoint3D,
        initial_gap: ContactPoint3D,
        kn: Float64,
        kt: Float64,
        friction: Float64,
        implex: Bool,
    ):
        self.dofs = dofs^
        self.ndm = ndm
        self.first_ndf = first_ndf
        self.size = size
        var x = _normalize(normal)
        var y: ContactPoint3D
        var z: ContactPoint3D
        if abs(x[1]) < 0.99:
            z = _normalize(_cross(x, ContactPoint3D(0.0, 1.0, 0.0, 0.0)))
            y = _normalize(_cross(z, x))
        else:
            y = _normalize(_cross(x, ContactPoint3D(0.0, 0.0, 1.0, 0.0)))
            z = _normalize(_cross(y, x))
        self.rotation = [x, y, z]
        self.initial_gap = ContactPoint3D(
            _dot(x, initial_gap), _dot(y, initial_gap), _dot(z, initial_gap), 0.0
        )
        self.kn = kn
        self.kt = kt
        self.friction = friction
        self.implex = implex
        self.committed = ASDContactPoint(
            ContactPoint3D(0.0), ContactPoint3D(0.0), 0.0, 0.0, 0.0, 1.0, 1.0
        )
        self.trial = self.committed
        self.predictor_stress = ContactPoint3D(0.0)
        self.older_excess_shear = 0.0
        self.older_residual_shear = 0.0

    def _strain(self, u: List[Float64]) -> ContactPoint3D:
        var first = ContactPoint3D(0.0)
        var second = ContactPoint3D(0.0)
        for i in range(self.ndm):
            first[i] = u[self.dofs[i]]
            second[i] = u[self.dofs[self.first_ndf + i]]
        var strain = ContactPoint3D(0.0)
        for i in range(3):
            strain[i] = (
                -_dot(self.rotation[i], first)
                + _dot(self.rotation[i], second)
                + self.initial_gap[i]
            )
        return strain

    def _constitutive_response(
        self, strain: ContactPoint3D, explicit_phase: Bool
    ) -> ASDContactPoint:
        ref previous = self.committed
        var normal_stress = self.kn * strain[0]
        var shear1 = previous.stress[1] + self.kt * (strain[1] - previous.strain[1])
        var shear2 = previous.stress[2] + self.kt * (strain[2] - previous.strain[2])
        var shear_norm = sqrt(shear1 * shear1 + shear2 * shear2)

        var residual_shear = previous.residual_shear
        if explicit_phase:
            residual_shear = max(
                0.0, previous.residual_shear + (previous.residual_shear - self.older_residual_shear)
            )
        elif normal_stress < 0.0:
            residual_shear = -self.friction * normal_stress
        elif not self.implex and strain[0] < 1.0e-6:
            residual_shear = 1.0e-10

        var total_shear = shear_norm + previous.plastic_slip * self.kt
        var excess_shear = previous.excess_shear
        if explicit_phase:
            excess_shear += previous.excess_shear - self.older_excess_shear
        else:
            excess_shear = max(excess_shear, total_shear - residual_shear)

        var plastic_slip = excess_shear / self.kt
        var effective_shear = (plastic_slip - previous.plastic_slip) * self.kt + residual_shear
        var damage = 0.0
        if plastic_slip > _EPSILON:
            damage = 1.0
            if effective_shear > _EPSILON:
                damage = 1.0 - residual_shear / effective_shear
        var in_compression = previous.in_compression if explicit_phase else (
            1.0 if normal_stress <= 0.0 else 0.0
        )
        var shear_scale = 1.0 - damage
        return ASDContactPoint(
            strain,
            ContactPoint3D(
                in_compression * normal_stress, shear_scale * shear1, shear_scale * shear2, 0.0
            ),
            plastic_slip,
            excess_shear,
            residual_shear,
            in_compression,
            shear_scale,
        )

    def resisting_force(self, committed: Bool = False) -> ZeroLengthContactVector:
        var stress = self.committed.stress if committed else self.trial.stress
        var force = ZeroLengthContactVector(fill=0.0)
        for i in range(self.ndm):
            var component = 0.0
            for j in range(3):
                component += self.rotation[j][i] * stress[j]
            force[i] = -component
            force[self.first_ndf + i] = component
        return force^

    def evaluate(
        mut self,
        u: List[Float64],
        form_tangent: Bool,
        mut matrix: List[Float64],
        initial: Bool = False,
    ) -> ZeroLengthContactVector:
        var strain = self._strain(u)
        self.trial = self._constitutive_response(strain, self.implex)
        if form_tangent:
            var tangent = _MaterialTangent(fill=0.0)
            if initial:
                if self.initial_gap[0] <= 1.0e-10:
                    tangent[0] = self.kn
                    tangent[4] = self.kt
                    tangent[8] = self.kt
            elif self.implex:
                tangent[0] = self.trial.in_compression * self.kn
                tangent[4] = self.trial.shear_scale * self.kt
                tangent[8] = tangent[4]
            else:
                for j in range(3):
                    var perturbed = strain
                    perturbed[j] = strain[j] + 1.0e-9
                    var plus = self._constitutive_response(perturbed, False)
                    perturbed[j] = strain[j] - 1.0e-9
                    var minus = self._constitutive_response(perturbed, False)
                    for i in range(3):
                        tangent[3 * i + j] = (plus.stress[i] - minus.stress[i]) / 2.0 / 1.0e-9
            self._transform_tangent(tangent, matrix)
        return self.resisting_force()

    def _transform_tangent(self, tangent: _MaterialTangent, mut matrix: List[Float64]):
        matrix.resize(self.size * self.size, 0.0)
        for i in range(self.size * self.size):
            matrix[i] = 0.0
        for i in range(self.ndm):
            for j in range(self.ndm):
                var term = 0.0
                for a in range(3):
                    var intermediate = 0.0
                    for b in range(3):
                        intermediate += tangent[3 * a + b] * self.rotation[b][j]
                    term += self.rotation[a][i] * intermediate
                matrix[i * self.size + j] = term
                matrix[(i + self.first_ndf) * self.size + j + self.first_ndf] = term
                matrix[(i + self.first_ndf) * self.size + j] = -term
                matrix[i * self.size + j + self.first_ndf] = -term

    def global_force_response(self) -> List[Float64]:
        var element_force = self.resisting_force(committed=True)
        var values = List[Float64](capacity=2 * self.ndm)
        for i in range(self.ndm):
            values.append(element_force[i])
        for i in range(self.ndm):
            values.append(element_force[self.first_ndf + i])
        return values^

    def response(self, kind: String) -> List[Float64]:
        var values: List[Float64] = []
        ref state = self.committed
        if kind == "slip" or kind == "slipMultiplier":
            values.append(state.plastic_slip)
        elif kind == "normalContactForce" or kind == "NormalContactForce":
            values.append(state.stress[0])
        elif kind == "tangentialContactForce" or kind == "TangentialContactForce":
            values.append(
                sqrt(state.stress[1] * state.stress[1] + state.stress[2] * state.stress[2])
            )
        elif kind == "cres":
            values.append(state.residual_shear)
            values.append(state.residual_shear)
            values.append(self.older_residual_shear)
        elif kind == "displacement" or kind == "dispJump":
            for i in range(self.ndm):
                var displacement = 0.0
                for j in range(3):
                    displacement += self.rotation[j][i] * state.strain[j]
                values.append(displacement)
        else:
            var result = state.stress
            var width = self.ndm
            if kind == "localForceImplex" or kind == "localForcesImplex":
                result = self.predictor_stress
                width = 3
                if self.ndm == 2:
                    result[2] = 0.0
            elif kind == "localDisplacement" or kind == "localDispJump":
                result = state.strain
            for i in range(width):
                values.append(result[i])
        return values^

    def commit(mut self, u: List[Float64]):
        var strain = self._strain(u)
        if self.implex:
            self.predictor_stress = self._constitutive_response(strain, True).stress
        self.trial = self._constitutive_response(strain, False)
        self.older_excess_shear = self.committed.excess_shear
        self.older_residual_shear = self.committed.residual_shear
        self.committed = self.trial
