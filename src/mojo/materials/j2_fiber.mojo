from std.math import sqrt
from std.os import abort

from dense_linalg import invert_section_matrix
from materials.j2_plasticity import J2History, J2Tangent, J2Trial, J2Vector, ROOT_TWO_THIRDS


@fieldwise_init
struct J2FiberDefinition(ImplicitlyCopyable, Movable):
    var modulus: Float64
    var poisson: Float64
    var yield_stress: Float64
    var yield_compression: Float64
    var isotropic: Float64
    var kinematic: Float64
    var order: Int

    def elastic_tangent(self) -> J2Tangent:
        var matrix = J2Tangent(fill=0.0)
        var shear = 0.5 * self.modulus / (1.0 + self.poisson)
        for i in range(1, self.order):
            matrix[7 * i] = shear
        matrix[0] = self.modulus
        if self.order == 5:
            matrix[0] /= 1.0 - self.poisson * self.poisson
            matrix[7] = matrix[0]
            matrix[1] = self.poisson * matrix[0]
            matrix[6] = matrix[1]
        return matrix^


def _flow_matrix(order: Int) -> J2Tangent:
    var matrix = J2Tangent(fill=0.0)
    matrix[0] = 2.0 / 3.0
    for i in range(1, order):
        matrix[7 * i] = 2.0
    if order == 5:
        matrix[7] = 2.0 / 3.0
        matrix[1] = -1.0 / 3.0
        matrix[6] = -1.0 / 3.0
    return matrix^


def _magnitude(order: Int, stress: J2Vector, flow: J2Tangent, mut gradient: J2Vector) -> Float64:
    var squared = 0.0
    for i in range(order):
        gradient[i] = 0.0
        for j in range(order):
            gradient[i] += flow[6 * i + j] * stress[j]
        squared += stress[i] * gradient[i]
    return sqrt(squared)


def j2_fiber_trial(
    material: J2FiberDefinition,
    committed: J2History,
    previous: J2History,
    strain: J2Vector,
) -> J2Trial:
    var order = material.order
    var elastic = material.elastic_tangent()
    var flow = _flow_matrix(order)
    var kinematic = (2.0 / 3.0) * material.kinematic
    var isotropic = (2.0 / 3.0) * material.isotropic
    var predictor = J2Vector(fill=0.0)
    var stress = J2Vector(fill=0.0)
    var update = J2Tangent(fill=0.0)
    var initial_tangent = J2Tangent(fill=0.0)
    for i in range(order):
        for j in range(order):
            stress[i] += elastic[6 * i + j] * (strain[j] - committed.plastic[j])
            for k in range(order):
                initial_tangent[6 * i + j] += elastic[6 * i + k] * flow[6 * k + j]
            update[6 * i + j] = initial_tangent[6 * i + j] + (kinematic if i == j else 0.0)
        var backstress = committed.backstress[i]
        predictor[i] = stress[i] - backstress
    var value = material.yield_stress
    if order == 5 and stress[0] + stress[1] < 0.0:
        value = material.yield_compression
    var flow_direction = J2Vector(fill=0.0)
    var relative = predictor.copy()
    var norm = _magnitude(order, relative, flow, flow_direction)
    var threshold = ROOT_TWO_THIRDS * (value + material.isotropic * committed.xi)
    var residual = J2Vector(fill=0.0)
    residual[order] = norm - threshold
    var history = committed
    if residual[order] < -2.220446049250313e-14:
        if order != 3:
            history.xi = previous.xi
        return J2Trial(history^, strain.copy(), stress^, elastic^)

    var delta = 0.0
    var tolerance = 1.0e-14 if order == 5 else 1.0e-14 * value
    var jacobian = J2Tangent(fill=0.0)
    var inverse = J2Tangent(fill=0.0)
    for _ in range(25):
        var error = 0.0
        for i in range(order + 1):
            error += residual[i] * residual[i]
        if sqrt(error) <= tolerance:
            break
        for i in range(order):
            jacobian[6 * i + order] = 0.0
            for j in range(order):
                jacobian[6 * i + j] = delta * update[6 * i + j] + (1.0 if i == j else 0.0)
                jacobian[6 * i + order] += update[6 * i + j] * relative[j]
            jacobian[6 * order + i] = (1.0 - isotropic * delta) * flow_direction[i] / norm
        jacobian[7 * order] = -isotropic * norm
        if not invert_section_matrix(jacobian, order + 1, inverse):
            abort("singular return mapping for J2 fiber material")
        for i in range(order + 1):
            var step = 0.0
            for j in range(order + 1):
                step += inverse[6 * i + j] * residual[j]
            if i == order:
                delta -= step
            else:
                relative[i] -= step
        norm = _magnitude(order, relative, flow, flow_direction)
        for i in range(order):
            var correction = 0.0
            for j in range(order):
                correction += update[6 * i + j] * relative[j]
            residual[i] = relative[i] - predictor[i] + delta * correction
        residual[order] = norm * (1.0 - isotropic * delta) - threshold
    history.xi += delta * ROOT_TWO_THIRDS * norm
    var beta = 1.0 + delta * kinematic
    for i in range(order):
        history.plastic[i] += delta * flow_direction[i]
        history.backstress[i] += delta * kinematic * relative[i]
        stress[i] = relative[i] + history.backstress[i]
        jacobian[6 * i + order] = 0.0
        for j in range(order):
            jacobian[6 * i + j] = delta / beta * initial_tangent[6 * i + j] + (
                1.0 if i == j else 0.0
            )
            jacobian[6 * i + order] += initial_tangent[6 * i + j] * relative[j] / (beta * beta)
        jacobian[6 * order + i] = (1.0 - isotropic * delta) * flow_direction[i] / norm / beta
    jacobian[7 * order] = -norm * kinematic / beta - isotropic * norm
    if not invert_section_matrix(jacobian, order + 1, inverse):
        abort("singular tangent for J2 fiber material")
    var tangent = J2Tangent(fill=0.0)
    for i in range(order):
        for j in range(order):
            for k in range(order):
                tangent[6 * i + j] += inverse[6 * i + k] * elastic[6 * k + j]
    return J2Trial(history^, strain.copy(), stress^, tangent^)
