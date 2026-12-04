from std.math import exp, sqrt
from materials.j2_plasticity import J2Vector, J2Tangent


@fieldwise_init
struct UVCDefinition(ImplicitlyCopyable, Movable):
    var modulus: Float64
    var poisson: Float64
    var yield_stress: Float64
    var saturation: Float64
    var saturation_rate: Float64
    var softening: Float64
    var softening_rate: Float64
    var backstress: List[Float64]
    var plane_stress: Bool

    def __init__(out self, *, copy: Self):
        self.modulus = copy.modulus
        self.poisson = copy.poisson
        self.yield_stress = copy.yield_stress
        self.saturation = copy.saturation
        self.saturation_rate = copy.saturation_rate
        self.softening = copy.softening
        self.softening_rate = copy.softening_rate
        self.backstress = copy.backstress.copy()
        self.plane_stress = copy.plane_stress

    def order(self) -> Int:
        return 3 if self.plane_stress else 6

    def shear(self) -> Float64:
        return self.modulus / (2.0 * (1.0 + self.poisson))

    def bulk(self) -> Float64:
        return self.modulus / (3.0 * (1.0 - 2.0 * self.poisson))

    def initial_tangent(self) -> J2Tangent:
        var value = J2Tangent(fill=0.0)
        if self.plane_stress:
            var E = self.modulus / (1.0 - self.poisson * self.poisson)
            value[0] = E
            value[7] = E
            value[1] = self.poisson * E
            value[6] = value[1]
            value[14] = (1.0 - self.poisson) * 0.5 * E
        else:
            for i in range(6):
                for j in range(6):
                    var volumetric = 1.0 if i < 3 and j < 3 else 0.0
                    var symmetric_identity = (1.0 if i < 3 else 0.5) if i == j else 0.0
                    value[6 * i + j] = volumetric * self.bulk() + 2.0 * self.shear() * (
                        symmetric_identity - volumetric / 3.0
                    )
        return value^

    def hardening(self, effective: Float64) -> Tuple[Float64, Float64]:
        var first = self.saturation * (1.0 - exp(-self.saturation_rate * effective))
        var second = self.softening * (1.0 - exp(-self.softening_rate * effective))
        return (
            self.yield_stress + first - second,
            self.saturation_rate * (self.saturation - first)
            - self.softening_rate * (self.softening - second),
        )


struct UVCHistory(ImplicitlyCopyable, Movable):
    var plastic: J2Vector
    var effective: Float64
    var backstress: Array[Float64, 48]

    def __init__(out self):
        self.plastic = J2Vector(fill=0.0)
        self.effective = 0.0
        self.backstress = Array[Float64, 48](fill=0.0)

    def __init__(out self, *, copy: Self):
        self.plastic = copy.plastic.copy()
        self.effective = copy.effective
        self.backstress = copy.backstress.copy()

    def alpha(self, i: Int) -> J2Vector:
        var value = J2Vector(fill=0.0)
        for j in range(6):
            value[j] = self.backstress[6 * i + j]
        return value^


struct UVCPoint(ImplicitlyCopyable, Movable):
    var committed: UVCHistory
    var committed_strain: J2Vector
    var committed_stress: J2Vector
    var committed_tangent: J2Tangent
    var trial: UVCHistory
    var strain: J2Vector
    var stress: J2Vector
    var tangent: J2Tangent

    def __init__(out self):
        self.committed = UVCHistory()
        self.committed_strain = J2Vector(fill=0.0)
        self.committed_stress = J2Vector(fill=0.0)
        self.committed_tangent = J2Tangent(fill=0.0)
        self.trial = UVCHistory()
        self.strain = J2Vector(fill=0.0)
        self.stress = J2Vector(fill=0.0)
        self.tangent = J2Tangent(fill=0.0)

    def __init__(out self, *, copy: Self):
        self.committed = copy.committed
        self.committed_strain = copy.committed_strain.copy()
        self.committed_stress = copy.committed_stress.copy()
        self.committed_tangent = copy.committed_tangent.copy()
        self.trial = copy.trial
        self.strain = copy.strain.copy()
        self.stress = copy.stress.copy()
        self.tangent = copy.tangent.copy()

    def commit(mut self):
        self.committed = self.trial
        self.committed_strain = self.strain.copy()
        self.committed_stress = self.stress.copy()
        self.committed_tangent = self.tangent.copy()

    def revert(mut self):
        self.trial = self.committed
        self.strain = self.committed_strain.copy()
        self.stress = self.committed_stress.copy()
        self.tangent = self.committed_tangent.copy()

    def evaluate(mut self, definition: UVCDefinition, strain: J2Vector):
        self.strain = strain.copy()
        self.trial = self.committed
        var elastic = definition.initial_tangent()
        var order = definition.order()
        self.stress = _apply(elastic, _difference(strain, self.committed.plastic), order)
        self.tangent = elastic.copy()
        var total_alpha = J2Vector(fill=0.0)
        for i in range(len(definition.backstress) // 2):
            for j in range(order):
                total_alpha[j] += self.committed.backstress[6 * i + j]
        if definition.plane_stress:
            self._plane_return(definition, elastic, total_alpha)
        else:
            self._solid_return(definition, elastic, total_alpha)

    def _kinematic(
        self, definition: UVCDefinition, normal: J2Vector, mut updated_alpha: J2Vector
    ) -> Float64:
        var modulus = 0.0
        var root = sqrt(2.0 / 3.0)
        updated_alpha = J2Vector(fill=0.0)
        for i in range(len(definition.backstress) // 2):
            var c = definition.backstress[2 * i]
            var gamma = definition.backstress[2 * i + 1]
            var attenuation = exp(-gamma * (self.trial.effective - self.committed.effective))
            var back = self.committed.alpha(i)
            modulus += c * attenuation - root * gamma * attenuation * _dot(normal, back, 6)
            for j in range(6):
                updated_alpha[j] += (
                    attenuation * back[j] + root * c / gamma * (1.0 - attenuation) * normal[j]
                )
        return modulus

    def _solid_return(
        mut self, definition: UVCDefinition, elastic: J2Tangent, initial_alpha: J2Vector
    ):
        var root = sqrt(2.0 / 3.0)
        var tolerance = 1.0e-10
        var shear = definition.shear()
        var relative = _difference(self.stress, initial_alpha)
        var pressure = (self.stress[0] + self.stress[1] + self.stress[2]) / 3.0
        for i in range(3):
            relative[i] -= pressure
        var norm = sqrt(_dot(relative, relative, 6))
        var normal = J2Vector(fill=0.0)
        for i in range(6):
            normal[i] = relative[i] / (tolerance + norm)
        if norm - root * definition.hardening(self.trial.effective)[0] <= tolerance:
            return

        var increment = 0.0
        var updated_alpha = J2Vector(fill=0.0)
        for _ in range(1000):
            var isotropic = definition.hardening(self.trial.effective)
            var kinematic = self._kinematic(definition, normal, updated_alpha)
            var projection = _dot(_difference(updated_alpha, initial_alpha), normal, 6)
            var residual = norm - (2.0 * shear * increment + root * isotropic[0] + projection)
            var denominator = -2.0 * shear * (1.0 + (kinematic + isotropic[1]) / (3.0 * shear))
            increment -= residual / denominator
            self.trial.effective = self.committed.effective + root * increment
            if abs(residual) < tolerance:
                break

        for i in range(6):
            self.trial.plastic[i] += (1.0 if i < 3 else 2.0) * increment * normal[i]
        self.stress = _apply(elastic, _difference(self.strain, self.trial.plastic), 6)
        for i in range(len(definition.backstress) // 2):
            var c = definition.backstress[2 * i]
            var gamma = definition.backstress[2 * i + 1]
            var attenuation = exp(-gamma * (self.trial.effective - self.committed.effective))
            for j in range(6):
                self.trial.backstress[6 * i + j] = (
                    attenuation * self.committed.backstress[6 * i + j]
                    + root * c / gamma * (1.0 - attenuation) * normal[j]
                )

        var alpha_diff = _difference(updated_alpha, initial_alpha)
        var kinematic = self._kinematic(definition, normal, updated_alpha)
        var isotropic = definition.hardening(self.trial.effective)[1]
        var beta = 1.0 + (kinematic + isotropic) / (3.0 * shear)
        var theta_1 = 1.0 - 2.0 * shear * increment / norm
        var theta_3 = 1.0 / (beta * norm)
        var theta_2 = 1.0 / beta + _dot(normal, alpha_diff, 6) * theta_3 - (1.0 - theta_1)
        for i in range(6):
            for j in range(6):
                var volumetric = 1.0 if i < 3 and j < 3 else 0.0
                var symmetric_identity = (1.0 if i < 3 else 0.5) if i == j else 0.0
                self.tangent[6 * i + j] = (
                    definition.bulk() * volumetric
                    + 2.0 * shear * theta_1 * (symmetric_identity - volumetric / 3.0)
                    - 2.0 * shear * theta_2 * normal[i] * normal[j]
                    + 2.0 * shear * theta_3 * alpha_diff[i] * normal[j]
                )
        _symmetrize(self.tangent, 6)

    def _plane_return(
        mut self, definition: UVCDefinition, elastic: J2Tangent, initial_alpha: J2Vector
    ):
        var tolerance = 1.0e-9
        var root = sqrt(2.0 / 3.0)
        var shear = definition.shear()
        var projection = J2Vector(fill=0.0)
        projection[0] = 1.0 / 3.0
        projection[1] = 1.0
        projection[2] = 2.0
        var stiffness = J2Vector(fill=0.0)
        stiffness[0] = definition.modulus / (1.0 - definition.poisson)
        stiffness[1] = 2.0 * shear
        stiffness[2] = shear
        var eta_trial = _rotate(_difference(self.stress, initial_alpha), True)
        var eta = eta_trial.copy()
        if _plane_residual(eta, definition.hardening(self.trial.effective)[0]) <= tolerance:
            return

        var increment = 0.0
        var norm = 0.0
        for _ in range(1000):
            var isotropic = definition.hardening(self.trial.effective)
            var alpha_correction = J2Vector(fill=0.0)
            var alpha_prime = J2Vector(fill=0.0)
            var beta = 0.0
            var beta_prime = 0.0
            for i in range(len(definition.backstress) // 2):
                var c = definition.backstress[2 * i]
                var gamma = definition.backstress[2 * i + 1]
                var attenuation = exp(-gamma * (self.trial.effective - self.committed.effective))
                beta += c / gamma * (1.0 - attenuation)
                beta_prime = (
                    beta_prime
                    - c * isotropic[1] / (gamma * isotropic[0] * isotropic[0]) * (1.0 - attenuation)
                    + c * attenuation / isotropic[0]
                )
                for j in range(3):
                    alpha_correction[j] += self.committed.backstress[6 * i + j] * attenuation
                    alpha_prime[j] += gamma * attenuation * self.committed.backstress[6 * i + j]
            beta = 1.0 + beta / isotropic[0]
            var eta_shift = _rotate(_difference(initial_alpha, alpha_correction), True)
            var diagonal = J2Vector(fill=0.0)
            for j in range(3):
                diagonal[j] = 1.0 / (beta + increment * projection[j] * stiffness[j])
                eta[j] = (eta_trial[j] + eta_shift[j]) * diagonal[j]
            norm = sqrt(_plane_norm_squared(eta))
            var prime = _rotate(alpha_prime, True)
            var denominator = 0.0
            for j in range(3):
                var derivative = (
                    -diagonal[j]
                    * diagonal[j]
                    * (beta_prime * root * norm + projection[j] * stiffness[j])
                )
                denominator += (
                    projection[j]
                    * eta[j]
                    * (
                        derivative * (eta_trial[j] + eta_shift[j])
                        + diagonal[j] * prime[j] * root * norm
                    )
                )
            denominator -= root * 2.0 / 3.0 * isotropic[0] * isotropic[1] * norm
            var residual = _plane_residual(eta, isotropic[0])
            increment -= residual / (denominator + tolerance)
            self.trial.effective = self.committed.effective + root * increment * norm
            if abs(residual) < tolerance:
                break
        var relative = _rotate(eta, False)
        var yield_stress = definition.hardening(self.trial.effective)[0]
        for i in range(len(definition.backstress) // 2):
            var c = definition.backstress[2 * i]
            var gamma = definition.backstress[2 * i + 1]
            var attenuation = exp(-gamma * (self.trial.effective - self.committed.effective))
            for j in range(3):
                self.trial.backstress[6 * i + j] = self.committed.backstress[
                    6 * i + j
                ] * attenuation + relative[j] / yield_stress * c / gamma * (1.0 - attenuation)
        var P = _plane_projection()
        var plastic_flow = _apply(P, relative, 3)
        for j in range(3):
            self.trial.plastic[j] += increment * plastic_flow[j]
        self.stress = _apply(elastic, _difference(self.strain, self.trial.plastic), 3)
        self.tangent = self._plane_tangent(definition, P, relative, increment, norm)

    def _plane_tangent(
        self,
        definition: UVCDefinition,
        P: J2Tangent,
        relative: J2Vector,
        increment: Float64,
        norm: Float64,
    ) -> J2Tangent:
        var isotropic = definition.hardening(self.trial.effective)
        var beta = 0.0
        var normal = J2Vector(fill=0.0)
        var h = J2Vector(fill=0.0)
        # In the pinned tangent routine beta is assembled before eK is evaluated.
        for i in range(len(definition.backstress) // 2):
            beta += definition.backstress[2 * i] / definition.backstress[2 * i + 1]
        beta = 1.0 + beta / isotropic[0]
        for j in range(3):
            normal[j] = relative[j] / norm
            h[j] = -(beta - 1.0) * isotropic[1] * relative[j] / isotropic[0]
        for i in range(len(definition.backstress) // 2):
            var c = definition.backstress[2 * i]
            var gamma = definition.backstress[2 * i + 1]
            var attenuation = exp(-gamma * (self.trial.effective - self.committed.effective))
            for j in range(3):
                h[j] += (
                    c * attenuation / isotropic[0] * relative[j]
                    - gamma * attenuation * self.committed.backstress[6 * i + j]
                )
        for j in range(3):
            h[j] *= sqrt(2.0 / 3.0)
        var A = _matrix_product(_outer(h, normal), P)
        for i in range(3):
            for j in range(3):
                A[6 * i + j] *= increment
            A[7 * i] += beta
        A = _inverse3(A)
        var Ah = _apply(A, h, 3)
        var modified_normal = J2Vector(fill=0.0)
        for j in range(3):
            modified_normal[j] = normal[j] - increment * Ah[j]
        var xi = _matrix_product(P, A)
        for i in range(3):
            for j in range(3):
                xi[6 * i + j] *= increment
        xi[0] += 1.0 / definition.modulus
        xi[7] += 1.0 / definition.modulus
        xi[1] -= definition.poisson / definition.modulus
        xi[6] -= definition.poisson / definition.modulus
        xi[14] += 2.0 * (1.0 + definition.poisson) / definition.modulus
        xi = _inverse3(xi)
        var h_tilde = _apply(xi, _apply(P, modified_normal, 3), 3)
        for j in range(3):
            h_tilde[j] += h[j]
        var theta_2 = 1.0 - 2.0 / 3.0 * isotropic[1] * increment
        var theta_1 = 2.0 / 3.0 * isotropic[1] + theta_2 * _dot(
            normal, _apply(P, _apply(A, h_tilde, 3), 3), 3
        )
        var correction = _matrix_product(
            _matrix_product(
                _matrix_product(_matrix_product(xi, P), _outer(modified_normal, normal)), P
            ),
            _matrix_product(A, xi),
        )
        for i in range(3):
            for j in range(3):
                xi[6 * i + j] -= theta_2 / theta_1 * correction[6 * i + j]
        _symmetrize(xi, 3)
        return xi^


def _difference(left: J2Vector, right: J2Vector) -> J2Vector:
    var result = J2Vector(fill=0.0)
    for i in range(6):
        result[i] = left[i] - right[i]
    return result^


def _dot(left: J2Vector, right: J2Vector, size: Int) -> Float64:
    var value = 0.0
    for i in range(size):
        value += (1.0 if i < 3 else 2.0) * (left[i] * right[i])
    return value


def _apply(matrix: J2Tangent, vector: J2Vector, size: Int) -> J2Vector:
    var value = J2Vector(fill=0.0)
    for i in range(size):
        for j in range(size):
            value[i] += matrix[6 * i + j] * vector[j]
    return value^


def _symmetrize(mut tangent: J2Tangent, size: Int):
    # Matrix::addMatrixTranspose reads the same storage it writes, in column order.
    for j in range(size):
        for i in range(size):
            tangent[6 * i + j] = 0.5 * tangent[6 * i + j] + 0.5 * tangent[6 * j + i]


def _rotate(value: J2Vector, transpose: Bool) -> J2Vector:
    var q = 1.0 / sqrt(2.0)
    var result = J2Vector(fill=0.0)
    result[0] = q * value[0] + (q if transpose else -q) * value[1]
    result[1] = -q * value[0] + q * value[1] if transpose else q * value[0] + q * value[1]
    result[2] = value[2]
    return result^


def _plane_norm_squared(eta: J2Vector) -> Float64:
    return (1.0 / 3.0) * eta[0] * eta[0] + eta[1] * eta[1] + 2.0 * eta[2] * eta[2]


def _plane_residual(eta: J2Vector, yield_stress: Float64) -> Float64:
    return 0.5 * _plane_norm_squared(eta) - (1.0 / 3.0) * yield_stress * yield_stress


def _plane_projection() -> J2Tangent:
    var P = J2Tangent(fill=0.0)
    P[0] = 2.0 / 3.0
    P[7] = P[0]
    P[1] = -1.0 / 3.0
    P[6] = P[1]
    P[14] = 2.0
    return P^


def _outer(a: J2Vector, b: J2Vector) -> J2Tangent:
    var out = J2Tangent(fill=0.0)
    for i in range(3):
        for j in range(3):
            out[6 * i + j] = a[i] * b[j]
    return out^


def _matrix_product(a: J2Tangent, b: J2Tangent) -> J2Tangent:
    var out = J2Tangent(fill=0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                out[6 * i + j] += a[6 * i + k] * b[6 * k + j]
    return out^


def _inverse3(A: J2Tangent) -> J2Tangent:
    var out = J2Tangent(fill=0.0)
    var det = (
        A[0] * A[7] * A[14]
        - A[0] * A[8] * A[13]
        - A[1] * A[6] * A[14]
        + A[1] * A[8] * A[12]
        + A[2] * A[6] * A[13]
        - A[2] * A[7] * A[12]
    )
    for i in range(3):
        for j in range(3):
            var factor = (1.0 if (i + j) % 2 == 0 else -1.0) / det
            var r = 1 if j == 0 else 0
            var s = 1 if j == 2 else 2
            var c = 1 if i == 0 else 0
            var d = 1 if i == 2 else 2
            out[6 * i + j] = factor * (A[6 * r + c] * A[6 * s + d] - A[6 * r + d] * A[6 * s + c])
    return out^
