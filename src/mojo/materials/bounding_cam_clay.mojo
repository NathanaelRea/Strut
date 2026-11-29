from std.collections import List
from std.os import abort
from std.math import atan, cos, exp, log, pow, sqrt
from std.utils import StaticTuple

from dense_linalg import lu_factorize_into, lu_solve_into
from materials.multi_yield import SoilTangent, SoilVector, _add_scaled, _deviator, _dot, _scaled

comptime _ROOT23 = 0.816496580927726
comptime _IDENTITY = SoilVector(1.0, 1.0, 1.0, 0.0, 0.0, 0.0)


def _trace(vector: SoilVector) -> Float64:
    return vector[0] + vector[1] + vector[2]


def _product(a: SoilVector, b: SoilVector) -> Float64:
    var result = 0.0
    for i in range(6):
        result += a[i] * b[i]
    return result


def _multiply(matrix: SoilTangent, vector: SoilVector) -> SoilVector:
    var result = SoilVector(fill=0.0)
    for i in range(6):
        for j in range(6):
            result[i] += matrix[6 * i + j] * vector[j]
    return result


def _matrix(size: Int) -> List[List[Float64]]:
    var result: List[List[Float64]] = []
    for _ in range(size):
        var row: List[Float64] = []
        row.resize(size, 0.0)
        result.append(row^)
    return result^


def _inverse(mut matrix: List[List[Float64]]) -> List[List[Float64]]:
    var size = len(matrix)
    var result = _matrix(size)
    var pivots: List[Int] = []
    var work: List[Float64] = []
    var solution: List[Float64] = []
    var unit: List[Float64] = []
    unit.resize(size, 0.0)
    lu_factorize_into(matrix, pivots)
    for column in range(size):
        unit[column] = 1.0
        lu_solve_into(matrix, pivots, unit, work, solution)
        for row in range(size):
            result[row][column] = solution[row]
        unit[column] = 0.0
    return result^


@fieldwise_init
struct BoundingCamClayDef(ImplicitlyCopyable):
    var density: Float64
    var shape: Float64
    var bulk: Float64
    var ocr: Float64
    var shear: Float64
    var alpha: Float64
    var compression_index: Float64
    var hardening: Float64
    var exponent: Float64

    def metric(self) -> SoilTangent:
        var result = SoilTangent(fill=0.0)
        var shape = self.shape / 3.0
        for i in range(6):
            result[7 * i] = 1.0 if i < 3 else 2.0
        for i in range(3):
            for j in range(3):
                result[6 * i + j] -= 1.0 / 3.0 - shape * shape
        return result


@fieldwise_init
struct _ElasticState(ImplicitlyCopyable):
    var mean: Float64
    var shear_stress: Float64
    var normal: SoilVector
    var first_modulus: Float64
    var second_modulus: Float64
    var coupling: Float64

    def stress(self) -> SoilVector:
        return _add_scaled(_scaled(_IDENTITY, self.mean), self.normal, _ROOT23 * self.shear_stress)

    def tangent(self) -> SoilTangent:
        var result = SoilTangent(fill=0.0)
        for i in range(6):
            for j in range(6):
                if i == j:
                    result[6 * i + j] += self.second_modulus * (2.0 / 3.0 if i < 3 else 1.0 / 3.0)
                result[6 * i + j] += (
                    self.first_modulus - (2.0 / 9.0) * self.second_modulus
                ) * _IDENTITY[i] * _IDENTITY[j] + _ROOT23 * self.coupling * (
                    _IDENTITY[i] * self.normal[j] + self.normal[i] * _IDENTITY[j]
                )
        return result


# OpenSees BoundingCamClay, including the local eight-variable Newton solve.
struct BoundingCamClayState(Copyable, Movable):
    var stress: SoilVector
    var strain: SoilVector
    var tangent: SoilTangent
    var state: StaticTuple[Float64, 7]
    var plastic_strain: SoilVector
    var committed_plastic_strain: SoilVector
    var committed_stress: SoilVector
    var center: SoilVector
    var committed_center: SoilVector
    var committed_scale: Float64
    var committed_bound: Float64
    var committed_radius: Float64
    var scale: Float64
    var radius: Float64
    var bound: Float64
    var reference_pressure: Float64
    var stress_ratio: Float64
    var compressibility: Float64
    var reference_strain: Float64
    var initialize_state: Bool
    var reversal: Bool

    def __init__(out self, definition: BoundingCamClayDef):
        var zero = SoilVector(fill=0.0)
        self.stress = zero
        self.strain = zero
        self.tangent = SoilTangent(fill=0.0)
        self.state = StaticTuple[Float64, 7](fill=0.0)
        self.plastic_strain = zero
        self.committed_plastic_strain = zero
        self.committed_stress = zero
        self.center = zero
        self.committed_center = zero
        self.committed_scale = definition.ocr - 1.0
        self.committed_bound = 1.0
        self.committed_radius = 1.0 / definition.ocr
        self.scale = self.committed_scale
        self.radius = self.committed_radius
        self.bound = self.committed_bound
        self.reference_pressure = 0.0
        self.stress_ratio = 1.0
        self.compressibility = 0.0001
        self.reference_strain = 0.0
        self.initialize_state = True
        self.reversal = False

    def _elastic_state(
        self, definition: BoundingCamClayDef, strain: SoilVector, elastic_stage: Bool
    ) -> _ElasticState:
        var deviator = _deviator(strain)
        for j in range(3, 6):
            deviator[j] *= 0.5
        var norm = sqrt(_dot(deviator, deviator))
        var es = _ROOT23 * norm
        var normal = SoilVector(fill=0.0)
        if not elastic_stage and norm >= 1.0e-13:
            normal = _scaled(deviator, 1.0 / norm)
        var pressure = self.reference_pressure * exp(
            (self.reference_strain - _trace(strain)) / self.compressibility
        )
        var mean = (1.0 + 1.5 * definition.alpha * es * es / self.compressibility) * pressure
        var shear = 3.0 * (definition.shear - definition.alpha * pressure)
        return _ElasticState(
            mean,
            shear * es,
            normal,
            definition.bulk if elastic_stage else -mean / self.compressibility,
            shear,
            3.0 * definition.alpha * es * pressure / self.compressibility,
        )

    def set_trial_strain(mut self, definition: BoundingCamClayDef, stage: Int, strain: SoilVector):
        self.strain = strain
        self.scale = self.committed_scale
        self.radius = self.committed_radius
        self.bound = self.committed_bound
        self.plastic_strain = self.committed_plastic_strain
        var trial = _add_scaled(strain, self.plastic_strain, -1.0)
        var elastic = self._elastic_state(definition, trial, stage == 0)
        var p = 0.0
        var q = 0.0
        if stage == 0:
            self.tangent = elastic.tangent()
            self.stress = _multiply(self.tangent, trial)
            p = _trace(self.stress) / 3.0
            var stress_deviator = _deviator(self.stress)
            var norm_sq = _product(stress_deviator, stress_deviator)
            for j in range(3, 6):
                norm_sq += stress_deviator[j] * stress_deviator[j]
            q = sqrt(1.5) * sqrt(norm_sq)
            if p != 0.0:
                var qc = _ROOT23 * q
                self.radius = -p / 2.0
                if q > 1.0e-10:
                    self.radius = sqrt(p * p + qc * qc) / sqrt(
                        2.0 - 2.0 * cos(3.141592654 + 2.0 * atan(qc / p))
                    )
                self.reference_pressure = -2.0 * self.radius / definition.shape
                self.compressibility = -p / definition.bulk
                self.stress_ratio = p / self.reference_pressure
                self.bound = definition.ocr * self.radius
                self.scale = self.bound / self.radius - 1.0
                self.initialize_state = False
        elif stage == 1:
            if not self.initialize_state:
                self.reference_strain = self.compressibility * log(self.stress_ratio) + _trace(
                    strain
                )
                self.initialize_state = True
                self.reversal = True
                elastic = self._elastic_state(definition, trial, False)
            var metric = definition.metric()
            self.stress = elastic.stress()
            var alpha = _scaled(
                _add_scaled(
                    _scaled(self.committed_center, self.scale), _IDENTITY, -1.0 / definition.shape
                ),
                self.bound / (1.0 + self.scale),
            )
            var xi = _add_scaled(self.stress, alpha, -1.0)
            var yield_value = _product(_multiply(metric, xi), xi) - self.radius * self.radius
            if yield_value <= -1.0e-7:
                if not self.reversal:
                    self.center = _scaled(self.committed_stress, 1.0 / self.committed_bound)
                    self.reversal = True
                var to_center = _add_scaled(self.stress, self.center, -self.bound)
                var to_bound = _add_scaled(self.stress, _IDENTITY, self.bound / definition.shape)
                var projection = _multiply(metric, to_center)
                var a = _product(projection, to_center)
                var b = 2.0 * _product(projection, to_bound)
                var c = _product(_multiply(metric, to_bound), to_bound) - self.bound * self.bound
                self.scale = (-b + sqrt(b * b - 4.0 * a * c)) / (2.0 * a)
                self.radius = self.bound / (1.0 + self.scale)
                if self.radius / self.bound < 0.1:
                    self.radius = 0.1 * self.bound
                    self.scale = self.bound / self.radius - 1.0
                self.tangent = elastic.tangent()
            elif yield_value > -1.0e-7:
                self._project(definition, metric, trial, elastic, alpha, xi, yield_value)
            p = elastic.mean
            q = elastic.shear_stress
        else:
            self.stress = SoilVector(fill=0.0)
        var dev_plastic = _deviator(self.plastic_strain)
        self.state[0] = p
        self.state[1] = q
        self.state[2] = _trace(self.plastic_strain)
        self.state[3] = _strain_norm(dev_plastic)
        self.state[4] = _strain_norm(self.plastic_strain)
        self.state[5] = self.radius
        self.state[6] = self.bound

    def _project(
        mut self,
        definition: BoundingCamClayDef,
        metric: SoilTangent,
        trial: SoilVector,
        mut elastic: _ElasticState,
        alpha_in: SoilVector,
        xi_in: SoilVector,
        yield_value: Float64,
    ):
        var alpha = alpha_in
        var xi = xi_in
        var gradient = _scaled(_multiply(metric, xi), 2.0)
        var theta = 1.0 / (definition.compression_index - self.compressibility)
        var rho = theta * self.bound
        var eta = theta * (
            definition.hardening * pow(self.scale, definition.exponent) + self.radius
        )
        var nu = (
            theta
            * definition.exponent
            * definition.hardening
            * pow(self.scale, definition.exponent - 1.0)
            * 0.0
        )
        var gamma = 0.0
        var elastic_strain = trial
        var residual: List[Float64] = []
        residual.resize(8, 0.0)
        residual[7] = yield_value
        var derivative = _add_scaled(self.committed_center, _IDENTITY, 1.0 / definition.shape)
        var metric_derivative = _multiply(metric, derivative)
        var pivots: List[Int] = []
        var work: List[Float64] = []
        var correction: List[Float64] = []
        for _ in range(25):
            var tangent = elastic.tangent()
            var metric_alpha = _multiply(metric, alpha)
            var jacobian = _matrix(8)
            var scale_factor = 1.0 + self.scale
            for i in range(6):
                for j in range(6):
                    var value = 0.0
                    for k in range(6):
                        value += metric[6 * i + k] * tangent[6 * k + j]
                    jacobian[i][j] = (
                        (1.0 if i == j else 0.0)
                        + 2.0 * gamma * value
                        - 2.0 * gamma * rho / self.bound * metric_alpha[i] * _IDENTITY[j]
                    )
                jacobian[i][6] = (
                    -2.0 * gamma * self.bound / (scale_factor * scale_factor) * metric_derivative[i]
                )
                jacobian[i][7] = gradient[i]
                jacobian[6][i] = (rho - scale_factor * eta) * _IDENTITY[i]
                for j in range(6):
                    jacobian[7][i] += gradient[j] * tangent[6 * j + i]
                jacobian[7][i] -= (
                    rho / self.bound * _product(gradient, alpha) + 2.0 * eta * self.radius
                ) * _IDENTITY[i]
            jacobian[6][6] = scale_factor * nu - self.radius
            jacobian[7][6] = 2.0 * self.radius * nu - self.radius / scale_factor * _product(
                gradient, derivative
            )
            lu_factorize_into(jacobian, pivots)
            lu_solve_into(jacobian, pivots, residual, work, correction)
            for i in range(6):
                elastic_strain[i] -= correction[i]
            self.scale -= correction[6]
            gamma -= correction[7]

            elastic = self._elastic_state(definition, elastic_strain, False)
            self.stress = elastic.stress()
            alpha = _scaled(
                _add_scaled(
                    _scaled(self.committed_center, self.scale), _IDENTITY, -1.0 / definition.shape
                ),
                self.bound / (1.0 + self.scale),
            )
            xi = _add_scaled(self.stress, alpha, -1.0)
            var metric_xi = _multiply(metric, xi)
            gradient = _scaled(metric_xi, 2.0)
            var plastic_volume = _trace(_add_scaled(trial, elastic_strain, -1.0))
            var denominator = 1.0 + theta * plastic_volume
            var hardening = definition.hardening * pow(self.scale, definition.exponent)
            self.bound = self.committed_bound / denominator
            self.radius = (self.committed_radius - theta * hardening * plastic_volume) / denominator
            rho = theta * self.bound / denominator
            eta = theta * (hardening + self.radius) / denominator
            nu = (
                theta
                * definition.exponent
                * definition.hardening
                * pow(self.scale, definition.exponent - 1.0)
                * plastic_volume
                / denominator
            )
            for i in range(6):
                residual[i] = elastic_strain[i] - trial[i] + gamma * gradient[i]
            residual[6] = self.bound - (1.0 + self.scale) * self.radius
            residual[7] = _product(metric_xi, xi) - self.radius * self.radius
            var norm_sq = 0.0
            for value in residual:
                norm_sq += value * value
            if sqrt(norm_sq) <= 1.0e-10:
                break

        self.plastic_strain = _add_scaled(self.strain, elastic_strain, -1.0)
        self.tangent = self._plastic_tangent(
            definition, metric, elastic, elastic_strain, gamma, rho, eta, nu, gradient
        )
        self.reversal = False
        self.center = self.committed_center

    def _plastic_tangent(
        self,
        definition: BoundingCamClayDef,
        metric: SoilTangent,
        elastic: _ElasticState,
        elastic_strain: SoilVector,
        gamma: Float64,
        rho: Float64,
        eta: Float64,
        nu: Float64,
        gradient: SoilVector,
    ) -> SoilTangent:
        var determinant = (
            elastic.first_modulus * elastic.second_modulus - elastic.coupling * elastic.coupling
        )
        var inverse_shear = 1.0 / elastic.second_modulus
        var normal = _deviator(elastic_strain)
        var norm = _strain_norm(normal)
        normal = _scaled(normal, 1.0 / norm if norm >= 1.0e-13 else 0.0)
        var scale = 1.0 / (1.0 + self.scale)
        var alpha_r = _scaled(
            _add_scaled(
                _scaled(self.committed_center, self.scale), _IDENTITY, -1.0 / definition.shape
            ),
            scale,
        )
        var alpha_scale = _scaled(
            _add_scaled(self.committed_center, _IDENTITY, 1.0 / definition.shape),
            scale * scale * self.bound,
        )
        var phi_r = _scaled(_multiply(metric, alpha_r), 2.0)
        var phi_scale = _scaled(_multiply(metric, alpha_scale), 2.0)
        var q = _matrix(4)
        q[0][0] = 1.0 - gamma * rho * _trace(phi_r)
        q[0][2] = -gamma * rho * _trace(phi_scale)
        q[0][3] = rho * _trace(gradient)
        q[1][0] = -gamma * eta * _trace(phi_r)
        q[1][1] = 1.0
        q[1][2] = nu - gamma * eta * _trace(phi_scale)
        q[1][3] = eta * _trace(gradient)
        q[2][0] = 1.0
        q[2][1] = -1.0 - self.scale
        q[2][2] = -self.radius
        q[3][0] = -_product(gradient, alpha_r)
        q[3][1] = -2.0 * self.radius
        q[3][2] = -_product(gradient, alpha_scale)
        var q_inverse = _inverse(q)
        var metric_identity = _multiply(metric, _IDENTITY)
        var zero = SoilVector(fill=0.0)
        var left = StaticTuple[SoilVector, 4](
            _scaled(phi_r, -gamma), zero, _scaled(phi_scale, -gamma), gradient
        )
        var right = StaticTuple[SoilVector, 4](
            _scaled(metric_identity, 2.0 * gamma * rho),
            _scaled(metric_identity, 2.0 * gamma * eta),
            zero,
            gradient,
        )
        var compliance = _matrix(6)
        for i in range(6):
            for j in range(6):
                var value = 2.0 * gamma * metric[6 * i + j]
                if i == j:
                    value += (1.5 if i < 3 else 3.0) * inverse_shear
                value += (elastic.second_modulus / determinant / 9.0 - 0.5 * inverse_shear) * (
                    _IDENTITY[i] * _IDENTITY[j]
                )
                value -= (
                    elastic.coupling
                    / determinant
                    / sqrt(6.0)
                    * (_IDENTITY[i] * normal[j] + normal[i] * _IDENTITY[j])
                )
                value += (
                    1.5
                    * (elastic.first_modulus / determinant - inverse_shear)
                    * (normal[i] * normal[j])
                )
                for a in range(4):
                    for b in range(4):
                        value -= left[a][i] * q_inverse[a][b] * right[b][j]
                compliance[i][j] = value
        var inverse = _inverse(compliance)
        var tangent = SoilTangent(fill=0.0)
        for i in range(6):
            for j in range(6):
                tangent[6 * i + j] = inverse[i][j]
        return tangent

    def commit(mut self):
        self.committed_plastic_strain = self.plastic_strain
        self.committed_stress = self.stress
        self.committed_center = self.center
        self.committed_scale = self.scale
        self.committed_bound = self.bound
        self.committed_radius = self.radius


def _strain_norm(vector: SoilVector) -> Float64:
    var squared = 0.0
    for i in range(3):
        squared += vector[i] * vector[i] + 0.5 * vector[i + 3] * vector[i + 3]
    return sqrt(squared)


struct BoundingCamClayPoints(Copyable, Movable):
    var definition: Optional[BoundingCamClayDef]
    var stage: Int
    var points: List[BoundingCamClayState]

    def __init__(out self, definition: Optional[BoundingCamClayDef] = None, count: Int = 0):
        self.definition = definition
        self.stage = 1
        self.points = []
        if definition:
            self.add_points(count)

    def add_points(mut self, count: Int):
        for _ in range(count):
            self.points.append(BoundingCamClayState(self.definition.value()))

    def step(mut self, point: Int, strain: SoilVector):
        self.points[point].set_trial_strain(self.definition.value(), self.stage, strain)

    def commit(mut self):
        for i in range(len(self.points)):
            self.points[i].commit()

    def record(
        self, point: Int, stress: Bool, dimensions: Int, internal: Bool = False
    ) -> List[Float64]:
        if point < 0 or point >= len(self.points):
            abort("BoundingCamClay recorder point out of range")
        ref material = self.points[point]
        var result: List[Float64] = []
        if internal:
            for i in range(7):
                result.append(material.state[i])
        else:
            var value = material.stress if stress else material.strain
            if dimensions == 2:
                return [value[0], value[1], value[3]]
            for i in range(6):
                result.append(value[i])
        return result^
