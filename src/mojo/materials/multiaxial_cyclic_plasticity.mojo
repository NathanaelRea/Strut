from std.collections import Array
from std.math import abs, pow, sqrt

comptime MCPVector = Array[Float64, 6]
comptime MCPTangent = Array[Float64, 36]
comptime _Tensor = SIMD[DType.float64, 16]
comptime _infinite_distance = 1.0e12


@fieldwise_init
struct MCPDefinition(ImplicitlyCopyable):
    var bulk: Float64
    var shear: Float64
    var strength: Float64
    var hardening: Float64
    var hardening_scale: Float64
    var hardening_power: Float64
    var integration_weight: Float64

    def radius(self) -> Float64:
        return sqrt(8.0 / 3.0) * self.strength

    def modulus(self, hardening: Float64) -> Float64:
        return 2.0 * self.shear * (1.0 - self.shear / (self.shear + hardening / 3.0))

    def hardening_at(self, distance: Float64) -> Float64:
        return self.hardening_scale * pow(distance, self.hardening_power) + self.hardening

    def initial_tangent(self) -> MCPTangent:
        return _mcp_tangent(self.bulk, 2.0 * self.shear, _Tensor(0), 0.0)


def _tensor(strain: MCPVector) -> _Tensor:
    var xy = 0.5 * strain[3]
    var yz = 0.5 * strain[4]
    var zx = 0.5 * strain[5]
    return [strain[0], xy, zx, xy, strain[1], yz, zx, yz, strain[2], 0, 0, 0, 0, 0, 0, 0]


def _sum_normal(x: _Tensor) -> Float64:
    return x[0] + x[4] + x[8]


def _diagonal(x: Float64) -> _Tensor:
    return [x, 0, 0, 0, x, 0, 0, 0, x, 0, 0, 0, 0, 0, 0, 0]


def _dot(a: _Tensor, b: _Tensor) -> Float64:
    var sum = 0.0
    for i in range(9):
        sum += a[i] * b[i]
    return sum


def _mcp_tangent(
    bulk: Float64, deviatoric: Float64, direction: _Tensor, scale: Float64
) -> MCPTangent:
    var tangent = MCPTangent(fill=0.0)
    var axes: Array[Int, 6] = [0, 4, 8, 1, 5, 2]
    for i in range(6):
        for j in range(6):
            var value = 0.0
            if i < 3 and j < 3:
                value = bulk + deviatoric * (2.0 / 3.0 if i == j else -1.0 / 3.0)
            elif i == j:
                value = 0.5 * deviatoric
            tangent[6 * i + j] = value - scale * direction[axes[i]] * direction[axes[j]]
    return tangent^


struct MCPPoint(ImplicitlyCopyable):
    var committed_strain: _Tensor
    var committed_stress: _Tensor
    var committed_backstress: _Tensor
    var committed_reversal: _Tensor
    var strain: _Tensor
    var stress: _Tensor
    var backstress: _Tensor
    var reversal: _Tensor
    var distance: Float64
    var trial_distance: Float64
    var first: Bool
    var tangent: MCPTangent

    def __init__(out self, mat: MCPDefinition):
        self.committed_strain = _Tensor(0)
        self.committed_stress = _Tensor(0)
        self.committed_backstress = _Tensor(0)
        self.committed_reversal = _Tensor(0)
        self.strain = _Tensor(0)
        self.stress = _Tensor(0)
        self.backstress = _Tensor(0)
        self.reversal = _Tensor(0)
        self.distance = _infinite_distance
        self.trial_distance = _infinite_distance
        self.first = True
        self.tangent = mat.initial_tangent()

    def __init__(out self, *, copy: Self):
        self.committed_strain = copy.committed_strain
        self.committed_stress = copy.committed_stress
        self.committed_backstress = copy.committed_backstress
        self.committed_reversal = copy.committed_reversal
        self.strain = copy.strain
        self.stress = copy.stress
        self.backstress = copy.backstress
        self.reversal = copy.reversal
        self.distance = copy.distance
        self.trial_distance = copy.trial_distance
        self.first = copy.first
        self.tangent = copy.tangent.copy()

    def commit(mut self):
        self.committed_strain = self.strain
        self.committed_stress = self.stress
        self.committed_backstress = self.backstress
        self.committed_reversal = self.reversal
        self.distance = self.trial_distance

    def evaluate(mut self, mat: MCPDefinition, strain: MCPVector) -> MCPVector:
        self.strain = _tensor(strain)
        var total_increment = self.strain - self.committed_strain
        var volume = _sum_normal(total_increment)
        var increment = total_increment - _diagonal(volume / 3.0)
        var old_pressure = _sum_normal(self.committed_stress) / 3.0
        var old_stress = self.committed_stress - _diagonal(old_pressure)
        self._integrate(mat, old_stress, increment, old_pressure + mat.bulk * volume)
        return [
            self.stress[0],
            self.stress[4],
            self.stress[8],
            self.stress[1],
            self.stress[5],
            self.stress[2],
        ]

    def response(self, stress: Bool, components: Int) -> List[Float64]:
        var tensor = self.stress if stress else self.strain
        var shear = 1.0 if stress else 2.0
        if components == 3:
            return [tensor[0], tensor[4], shear * tensor[1]]
        return [
            tensor[0],
            tensor[4],
            tensor[8],
            shear * tensor[1],
            shear * tensor[5],
            shear * tensor[2],
        ]

    def _integrate(
        mut self, mat: MCPDefinition, old_stress: _Tensor, increment: _Tensor, pressure: Float64
    ):
        var twomu = 2.0 * mat.shear
        var increment_square = _dot(increment, increment)
        var increment_norm = sqrt(increment_square)
        var radius = mat.radius()
        var unloaded = False
        var modulus = twomu
        var distance = _infinite_distance
        var splitting_modulus = 0.0
        var base_hardening = mat.hardening_at(self.distance)
        var mode = 0
        var alpha = 0.0
        self.reversal = self.committed_reversal
        if self.first:
            self.first = False
            self.committed_backstress = old_stress
            self.committed_reversal = old_stress
            self.reversal = old_stress
            self.distance = _infinite_distance
        elif increment_norm > 1.0e-10:
            var shifted = old_stress - self.committed_backstress
            var on_surface = sqrt(_dot(shifted, shifted)) - radius >= 0.0
            var center = self.reversal + (self.committed_backstress - self.reversal) / (
                1.0 + self.distance
            )
            var direction = old_stress - center
            var loading = _dot(direction, increment) / sqrt(_dot(direction, direction))
            if loading < 1.0e-10 * increment_norm:
                self.distance = _infinite_distance
                self.reversal = old_stress
                unloaded = True
            elif on_surface:
                var predictor = shifted + twomu * increment
                if sqrt(_dot(predictor, predictor)) - radius > 0.0:
                    mode = 1
                else:
                    self.distance = _infinite_distance
                    self.reversal = old_stress
                    unloaded = True
            else:
                modulus = mat.modulus(base_hardening)
                distance = self.distance
                var weighted = (1.0 - mat.integration_weight) * base_hardening
                splitting_modulus = mat.modulus(weighted + mat.integration_weight * mat.hardening)
                var predictor = (old_stress + modulus * increment) - self.committed_backstress
                var split_trial = shifted + splitting_modulus * increment
                var split_outside = sqrt(_dot(split_trial, split_trial)) - radius >= 0.0
                if sqrt(_dot(predictor, predictor)) - radius >= 0.0 and split_outside:
                    mode = 2
                else:
                    (modulus, distance) = _solve_subsurface(
                        mat,
                        modulus,
                        distance,
                        weighted,
                        old_stress,
                        self.reversal,
                        shifted,
                        increment,
                    )
                    if distance <= 0.0:
                        distance = 0.0
                        modulus = splitting_modulus
                        if split_outside:
                            mode = 2
                if mode == 2:
                    var product = _dot(shifted, increment)
                    var radicand = product * product + increment_square * (
                        radius * radius - _dot(shifted, shifted)
                    )
                    alpha = (-product + sqrt(radicand)) / (
                        splitting_modulus * increment_norm * increment_norm
                    )
                    if alpha > 1.0 or alpha < 0.0 or radicand < 0.0:
                        alpha = 0.0
                        mode = 1
        if mode == 0:
            var stress = old_stress + modulus * increment
            self.stress = stress + _diagonal(pressure)
            self.backstress = self.committed_backstress
            var shifted = stress - self.backstress
            if sqrt(_dot(shifted, shifted)) - radius >= 0.0 and not unloaded:
                mode = 1
            self.tangent = _mcp_tangent(mat.bulk, modulus, _Tensor(0), 0.0)
        if mode > 0:
            if mode == 1:
                alpha = 0.0
                splitting_modulus = 0.0
            var remainder = 1.0 - alpha
            var split = alpha * splitting_modulus * increment
            var shifted_trial = (
                old_stress + split + remainder * twomu * increment - self.committed_backstress
            )
            var shifted_norm = sqrt(_dot(shifted_trial, shifted_trial))
            var gamma = (
                (shifted_norm - radius) / (twomu + (2.0 / 3.0) * mat.hardening) * (1.0 - 1.0e-8)
            )
            self.backstress = (
                self.committed_backstress
                + (2.0 / 3.0) * mat.hardening * gamma * shifted_trial / shifted_norm
            )
            self.stress = (
                old_stress
                + split
                + twomu * (remainder * increment - gamma * shifted_trial / shifted_norm)
                + _diagonal(pressure)
            )
            distance = 0.0
            var theta1 = 1.0 - twomu * gamma / shifted_norm
            var theta2 = 1.0 / (1.0 + mat.hardening / 3.0 / mat.shear) - (1.0 - theta1)
            self.tangent = _mcp_tangent(
                mat.bulk,
                remainder * twomu * theta1 + alpha * splitting_modulus,
                shifted_trial / shifted_norm,
                remainder * twomu * theta2,
            )
        self.trial_distance = distance


def _solve_subsurface(
    mat: MCPDefinition,
    var modulus: Float64,
    var distance: Float64,
    weighted: Float64,
    old_stress: _Tensor,
    reversal: _Tensor,
    shifted: _Tensor,
    increment: _Tensor,
) -> Tuple[Float64, Float64]:
    for i in range(61):
        var hardening = weighted + mat.integration_weight * mat.hardening_at(distance)
        var delta = modulus * increment
        var radial = old_stress + delta - reversal
        var point = shifted + delta + distance * radial
        var norm = sqrt(_dot(point, point))
        var r1 = modulus - mat.modulus(hardening)
        var r2 = mat.radius() - norm
        if i == 60 or distance <= 0.0 or not (sqrt(r1 * r1 + r2 * r2) > 1.0e-6):
            break
        var denom = mat.shear + hardening / 3.0
        var b = (
            -(2.0 / 3.0)
            * mat.integration_weight
            * mat.shear
            * mat.shear
            / (denom * denom)
            * mat.hardening_scale
            * mat.hardening_power
            * pow(distance, mat.hardening_power - 1.0)
        )
        var c = 0.0
        var d = 0.0
        if norm > 1.0e-16:
            c = -_dot(point, increment) * (1.0 + distance) / norm
            d = -_dot(point, radial) / norm
        var determinant = d - c * b
        if abs(determinant) >= 1.0e-16:
            modulus += -(d * r1 - b * r2) / determinant
            distance += -(-c * r1 + r2) / determinant
    return (modulus, distance)
