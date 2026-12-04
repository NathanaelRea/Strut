from dense_linalg import invert_section_matrix
from std.math import sqrt
from std.os import abort

from sections.nd_fiber import NDSectionResponse, SectionMatrix, SectionVector


@fieldwise_init
struct EllipticalDefinition(ImplicitlyCopyable, Movable):
    var e1: Float64
    var e2: Float64
    var yield_1: Float64
    var yield_2: Float64
    var isotropic: Float64
    var kinematic_1: Float64
    var kinematic_2: Float64
    var code_1: Int
    var code_2: Int

    def initial_tangent(self) -> SectionMatrix:
        var tangent = SectionMatrix(fill=0.0)
        tangent[0] = self.e1
        tangent[7] = self.e2
        return tangent^


@fieldwise_init
struct EllipticalHistory(ImplicitlyCopyable, Movable):
    var plastic_1: Float64
    var plastic_2: Float64
    var alpha: Float64


def elliptical_trial(
    definition: EllipticalDefinition,
    committed: EllipticalHistory,
    deformation: SectionVector,
    mut trial: EllipticalHistory,
) -> NDSectionResponse:
    var response = NDSectionResponse()
    response.tangent = definition.initial_tangent()
    var elastic = [definition.e1, definition.e2]
    var hardening = [definition.kinematic_1, definition.kinematic_2]
    var plastic = [committed.plastic_1, committed.plastic_2]
    var metric = [
        1.0 / (definition.yield_1 * definition.yield_1),
        1.0 / (definition.yield_2 * definition.yield_2),
    ]
    var shifted = SectionVector(fill=0.0)
    for i in range(2):
        response.force[i] = elastic[i] * (deformation[i] - plastic[i])
        shifted[i] = response.force[i] - hardening[i] * plastic[i]
    var norm = sqrt(shifted[0] * metric[0] * shifted[0] + shifted[1] * metric[1] * shifted[1])
    var yield_error = norm - (1.0 + definition.isotropic * committed.alpha)
    trial = committed
    if yield_error < -2.220446049250313e-15:
        return response^

    var solution = shifted.copy()
    var residual = SectionVector(fill=0.0)
    residual[2] = yield_error
    var normal = SectionVector(fill=0.0)
    var jacobian = SectionMatrix(fill=0.0)
    var inverse = SectionMatrix(fill=0.0)
    for i in range(2):
        normal[i] = metric[i] * solution[i] / norm
    for _ in range(25):
        var residual_norm = sqrt(
            residual[0] * residual[0] + residual[1] * residual[1] + residual[2] * residual[2]
        )
        if residual_norm <= 1.0e-14:
            break
        var multiplier = solution[2]
        for i in range(2):
            var stiffness = elastic[i] + hardening[i]
            for j in range(2):
                var derivative = (metric[i] if i == j else 0.0) - normal[i] * normal[j]
                jacobian[6 * i + j] = (
                    1.0 if i == j else 0.0
                ) + multiplier / norm * stiffness * derivative
            jacobian[6 * i + 2] = stiffness * normal[i]
            jacobian[12 + i] = normal[i]
        jacobian[14] = -definition.isotropic
        if not invert_section_matrix(jacobian, 3, inverse):
            abort("singular Elliptical2 return-map Jacobian")
        for i in range(3):
            for j in range(3):
                solution[i] -= inverse[6 * i + j] * residual[j]
        norm = sqrt(solution[0] * metric[0] * solution[0] + solution[1] * metric[1] * solution[1])
        for i in range(2):
            normal[i] = metric[i] * solution[i] / norm
            residual[i] = (
                solution[i] - shifted[i] + solution[2] * (elastic[i] + hardening[i]) * normal[i]
            )
        residual[2] = norm - (1.0 + definition.isotropic * (committed.alpha + solution[2]))

    var multiplier = solution[2]
    trial.plastic_1 = plastic[0] + multiplier * normal[0]
    trial.plastic_2 = plastic[1] + multiplier * normal[1]
    trial.alpha = committed.alpha + multiplier
    response.force[0] = solution[0] + hardening[0] * trial.plastic_1
    response.force[1] = solution[1] + hardening[1] * trial.plastic_2

    var a = SectionMatrix(fill=0.0)
    var b = SectionMatrix(fill=0.0)
    var inv_a = SectionMatrix(fill=0.0)
    for i in range(2):
        for j in range(2):
            var derivative = (metric[i] if i == j else 0.0) - normal[i] * normal[j]
            a[6 * i + j] = (1.0 if i == j else 0.0) + multiplier / norm * hardening[i] * derivative
            b[6 * i + j] = multiplier / norm * elastic[i] * derivative
    if not invert_section_matrix(a, 2, inv_a):
        abort("singular Elliptical2 hardening tangent")
    var backstress_derivative = SectionVector(fill=0.0)
    for i in range(2):
        for j in range(2):
            backstress_derivative[i] += inv_a[6 * i + j] * hardening[j] * normal[j]
            jacobian[6 * i + j] = 1.0 if i == j else 0.0
            for k in range(2):
                jacobian[6 * i + j] += b[6 * i + k] * inv_a[6 * k + j]
        jacobian[12 + i] = normal[0] * inv_a[i] + normal[1] * inv_a[6 + i]
    for i in range(2):
        jacobian[6 * i + 2] = elastic[i] * normal[i] - (
            b[6 * i] * backstress_derivative[0] + b[6 * i + 1] * backstress_derivative[1]
        )
    jacobian[14] = (
        -(normal[0] * backstress_derivative[0] + normal[1] * backstress_derivative[1])
        - definition.isotropic
    )
    if not invert_section_matrix(jacobian, 3, inverse):
        abort("singular Elliptical2 consistent tangent")
    for i in range(2):
        for j in range(2):
            response.tangent[6 * i + j] = elastic[j] * inverse[6 * i + j]
    return response^
