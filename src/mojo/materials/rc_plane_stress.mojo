from std.collections import Array
from std.math import abs, atan, cos, pow, sin, sqrt
from materials.uniaxial.concrete_z01 import (
    ConcreteWallVariables,
    ConcreteZ01Definition,
    ConcreteZ01State,
)
from materials.uniaxial.steel_z01 import SteelZ01Definition, SteelZ01State

comptime _Tensor = SIMD[DType.float64, 4]
comptime _Matrix = Array[Float64, 9]


@fieldwise_init
struct RCReinforcementInput(ImplicitlyCopyable):
    var material: Int
    var angle: Float64
    var ratio: Float64
    var prestress: Float64


struct RCPlaneStressInput(ImplicitlyCopyable):
    var fixed_angle: Bool
    var prestressed: Bool
    var concrete1: Int
    var concrete2: Int
    var strength: Float64
    var yield_first: Float64
    var yield_second: Float64
    var steel_modulus: Float64
    var reinforcement: List[RCReinforcementInput]

    def __init__(
        out self,
        fixed_angle: Bool,
        prestressed: Bool,
        concrete1: Int,
        concrete2: Int,
        strength: Float64,
        yield_first: Float64,
        yield_second: Float64,
        steel_modulus: Float64,
        var reinforcement: List[RCReinforcementInput],
    ):
        self.fixed_angle = fixed_angle
        self.prestressed = prestressed
        self.concrete1 = concrete1
        self.concrete2 = concrete2
        self.strength = strength
        self.yield_first = yield_first
        self.yield_second = yield_second
        self.steel_modulus = steel_modulus
        self.reinforcement = reinforcement^

    def __init__(out self, *, copy: Self):
        self.fixed_angle = copy.fixed_angle
        self.prestressed = copy.prestressed
        self.concrete1 = copy.concrete1
        self.concrete2 = copy.concrete2
        self.strength = copy.strength
        self.yield_first = copy.yield_first
        self.yield_second = copy.yield_second
        self.steel_modulus = copy.steel_modulus
        self.reinforcement = copy.reinforcement.copy()

    def yield_strains(self) -> SIMD[DType.float64, 4]:
        var first = self.reinforcement[0].ratio
        var second = self.reinforcement[1].ratio
        if self.prestressed:
            if len(self.reinforcement) == 4:
                first = max(0.0, max(first, second))
                second = max(0.0, max(self.reinforcement[2].ratio, self.reinforcement[3].ratio))
        else:
            first = min(first, second)
            if len(self.reinforcement) == 4:
                first = 0.0
                for steel in self.reinforcement:
                    first = max(first, steel.ratio)
            first = max(first, 0.0025)
            second = first
        var first_threshold = self._yield_strain(self.yield_first, first)
        var second_threshold = self._yield_strain(self.yield_second, second)
        if len(self.reinforcement) == 4:
            return [first_threshold, first_threshold, second_threshold, second_threshold]
        return [first_threshold, second_threshold, 0.0, 0.0]

    def _yield_strain(self, yield_stress: Float64, ratio: Float64) -> Float64:
        var factor = pow(0.31 * sqrt(self.strength) / yield_stress, 1.5) / ratio
        return yield_stress / self.steel_modulus * (0.91 - 2.0 * factor) / (0.98 - 0.25 * factor)

    def strain_tensor(self, strain: _Tensor, starting_angle: Bool = False) -> _Tensor:
        var tensor = _Tensor(strain[0], strain[1], 0.5 * strain[2], 0.0)
        if self.prestressed:
            var first_cosine = cos(self.reinforcement[0].angle)
            for i in range(len(self.reinforcement)):
                ref steel = self.reinforcement[i]
                var c = cos(steel.angle)
                var s = sin(steel.angle)
                # The fixed-angle four-steel model uses the first cosine for both prestress shears.
                var shear_cosine = first_cosine if self.fixed_angle and starting_angle else c
                tensor += steel.prestress * _Tensor(c * c, s * s, -2.0 * shear_cosine * s, 0.0)
        return tensor


def _rotate(angle: Float64) -> _Matrix:
    var c = cos(angle)
    var s = sin(angle)
    var cc = c * c
    var ss = s * s
    var cs = c * s
    return [cc, ss, 2.0 * cs, ss, cc, -2.0 * cs, -cs, cs, cc - ss]


def _matmul(first: _Matrix, second: _Matrix) -> _Matrix:
    var result = _Matrix(fill=0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                result[3 * i + j] += first[3 * i + k] * second[3 * k + j]
    return result^


def _product(matrix: _Matrix, vector: _Tensor) -> _Tensor:
    var result = _Tensor(0.0)
    for i in range(3):
        for j in range(3):
            result[i] += matrix[3 * i + j] * vector[j]
    return result


def _angle(value: _Tensor, pi: Float64) -> Float64:
    if abs(value[0] - value[1]) < 1.0e-7:
        return 0.25 * pi
    if abs(value[2]) < 1.0e-7:
        return 0.0
    var delta = 0.5 * atan(abs(2.0 * 1.0e6 * value[2] / (1.0e6 * value[0] - 1.0e6 * value[1])))
    var angle = delta if value[0] > value[1] and value[2] > 0.0 else (
        pi - delta if value[0]
        > value[1] else (0.5 * pi - delta if value[2] > 0.0 else 0.5 * pi + delta)
    )
    while angle - 0.5 * pi > 1.0e-8:
        angle -= 0.5 * pi
    return angle


def _coupling(principal: _Tensor, steel_strain: Float64, yielded: Bool) -> _Matrix:
    var v12 = 0.0
    var v21 = 0.0
    if principal[0] <= 0.0 and principal[1] <= 0.0:
        v12 = 0.95 if yielded or steel_strain > 0.002 else 0.2 + 375.0 * max(0.0, steel_strain)
        v21 = v12
    elif principal[0] <= 0.0 or principal[1] <= 0.0:
        var ratio = 1.0 if yielded or steel_strain > 0.002 else (
            0.2 + 400.0 * max(0.0, steel_strain)
        )
        if principal[0] > 0.0:
            v12 = ratio
        else:
            v21 = ratio
    var scale = 1.0 / (1.0 - v12 * v21)
    return [scale, v12 * scale, 0.0, v21 * scale, scale, 0.0, 0.0, 0.0, 1.0]


struct RCPlaneStressPoint(ImplicitlyCopyable):
    var input: RCPlaneStressInput
    var weight: Float64
    var concrete_def1: ConcreteZ01Definition
    var concrete_def2: ConcreteZ01Definition
    var steel_defs: List[SteelZ01Definition]
    var concrete1: ConcreteZ01State
    var concrete2: ConcreteZ01State
    var steel_states: List[SteelZ01State]
    var stress: _Tensor
    var tangent: _Matrix
    var yielded: Bool

    def __init__(
        out self,
        input: RCPlaneStressInput,
        weight: Float64,
        concrete1: ConcreteZ01Definition,
        concrete2: ConcreteZ01Definition,
        var steel_defs: List[SteelZ01Definition],
    ):
        self.input = input
        self.weight = weight
        self.concrete_def1 = concrete1
        self.concrete_def2 = concrete2
        self.steel_defs = steel_defs^
        self.concrete1 = ConcreteZ01State(concrete1)
        self.concrete2 = ConcreteZ01State(concrete2)
        self.steel_states = []
        for steel in self.steel_defs:
            self.steel_states.append(SteelZ01State(steel.modulus))
        self.stress = _Tensor(0.0)
        self.tangent = _Matrix(fill=0.0)
        self.yielded = False

    def __init__(out self, *, copy: Self):
        self.input = copy.input
        self.weight = copy.weight
        self.concrete_def1 = copy.concrete_def1
        self.concrete_def2 = copy.concrete_def2
        self.steel_defs = copy.steel_defs.copy()
        self.concrete1 = copy.concrete1
        self.concrete2 = copy.concrete2
        self.steel_states = copy.steel_states.copy()
        self.stress = copy.stress
        self.tangent = copy.tangent.copy()
        self.yielded = copy.yielded

    def commit(mut self):
        self.concrete1.commit()
        self.concrete2.commit()
        for i in range(len(self.steel_states)):
            self.steel_states[i].commit()

    def revert(mut self):
        self.concrete1.revert()
        self.concrete2.revert()
        for i in range(len(self.steel_states)):
            self.steel_states[i].revert()

    def evaluate(mut self, strain: _Tensor):
        var tensor = self.input.strain_tensor(strain)
        var pi = 3.14159265359 if self.input.fixed_angle else 3.1415926535
        var angle = _angle(self.input.strain_tensor(strain, starting_angle=True), pi)
        var thresholds = self.input.yield_strains()
        for i in range(len(self.steel_states)):
            self.yielded = self.yielded or self.steel_states[i].committed[0] > thresholds[i]
        self._at_angle(tensor, angle)
        if not self.input.fixed_angle or self._angle_error(angle, pi) < 0.0088:
            return
        var lower = angle
        var upper = angle
        var best_error = 100.0
        var best_angle = 100.0
        var converged = False
        while not converged and (lower > 0.0 or upper < 0.5 * pi):
            lower -= pi / 360.0
            upper += pi / 360.0
            if lower > 0.0:
                self._at_angle(tensor, lower)
                var error = self._angle_error(lower, pi)
                if error < best_error:
                    best_error = error
                    best_angle = lower
                converged = error < 0.0088
            if upper < 0.5 * pi:
                self._at_angle(tensor, upper)
                var error = self._angle_error(upper, pi)
                if error < best_error:
                    best_error = error
                    best_angle = upper
                converged = converged or error < 0.0088
        if not converged:
            self._at_angle(tensor, best_angle)

    def _angle_error(self, angle: Float64, pi: Float64) -> Float64:
        var delta = angle - _angle(self.stress, pi)
        return min(abs(delta), min(abs(delta + 0.5 * pi), abs(-delta + 0.5 * pi)))

    def _at_angle(mut self, tensor: _Tensor, angle: Float64):
        var transform = _rotate(angle)
        var inverse = _rotate(-angle)
        var principal = _product(transform, tensor)
        var steel_strain = 0.0
        for steel in self.input.reinforcement:
            steel_strain = max(steel_strain, _product(_rotate(steel.angle), tensor)[0])
        var coupling = _coupling(principal, steel_strain, self.yielded)
        var compatible = _matmul(coupling, transform)
        # The second concrete strain uses the updated first component in OpenSees.
        var concrete_strain1 = coupling[0] * principal[0] + coupling[1] * principal[1]
        var concrete_strain2 = coupling[3] * concrete_strain1 + coupling[4] * principal[1]
        var scale1 = 1.0
        var scale2 = 1.0
        if self.input.prestressed:
            scale1 = 0.5 * atan(2.0 * principal[2] / (principal[0] - principal[1]))
            scale2 = 0.5 * atan(2.0 * principal[2] / (principal[1] - principal[0]))
        self.concrete1.wall = ConcreteWallVariables(2.0, 1.0, 1.0, scale1, concrete_strain2)
        self.concrete2.wall = ConcreteWallVariables(2.0, 1.0, 1.0, scale2, concrete_strain1)
        self.concrete1.evaluate(self.concrete_def1, concrete_strain1)
        self.concrete2.evaluate(self.concrete_def2, concrete_strain2)
        var shear = 0.01
        if self.input.fixed_angle:
            shear = 10000.0 if principal[0] == principal[1] else min(
                10000.0,
                abs(
                    (self.concrete1.stress - self.concrete2.stress) / (principal[0] - principal[1])
                ),
            )
        var concrete_tangent: _Matrix = [
            self.concrete1.tangent,
            self.concrete1.transverse_tangent(self.concrete_def1),
            0.0,
            self.concrete2.transverse_tangent(self.concrete_def2),
            self.concrete2.tangent,
            0.0,
            0.0,
            0.0,
            shear,
        ]
        self.stress = _product(
            inverse,
            _Tensor(self.concrete1.stress, self.concrete2.stress, shear * principal[2], 0.0),
        )
        self.tangent = _matmul(inverse, _matmul(concrete_tangent, compatible))
        for k in range(len(self.steel_states)):
            ref steel = self.input.reinforcement[k]
            ref state = self.steel_states[k]
            var compatibility = _matmul(_rotate(steel.angle - angle), compatible)
            var inverse_rotation = _rotate(-steel.angle)
            state.evaluate(self.steel_defs[k], _product(compatibility, tensor)[0])
            for i in range(3):
                self.stress[i] += inverse_rotation[3 * i] * steel.ratio * state.stress
                for j in range(3):
                    self.tangent[3 * i + j] += inverse_rotation[3 * i] * (
                        steel.ratio * state.tangent * compatibility[j]
                    )
        for i in range(3):
            self.tangent[3 * i + 2] *= 0.5
