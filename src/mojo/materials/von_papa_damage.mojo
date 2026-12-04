from std.collections import Array
from std.math import abs, exp, log, pow, sqrt

comptime _Vector = SIMD[DType.float64, 4]
comptime _History = SIMD[DType.float64, 8]
comptime _Jump = SIMD[DType.int, 4]


@fieldwise_init
struct VonPapaDamageDefinition(ImplicitlyCopyable):
    var E1: Float64
    var E2: Float64
    var nu12: Float64
    var nu21: Float64
    var G12: Float64
    var density: Float64
    var Xt: Float64
    var Xc: Float64
    var Yt: Float64
    var Yc: Float64
    var S: Float64
    var c1: Float64
    var c2: Float64
    var c3: Float64
    var c4: Float64
    var c5: Float64
    var c6: Float64
    var c7: Float64
    var c8: Float64
    var c9: Float64
    var b: Float64

    def tangent(self, damage: _Vector) -> Array[Float64, 9]:
        var denominator = 1.0 - self.nu12 * self.nu21
        var E1 = self.E1 / denominator
        var E2 = self.E2 / denominator
        var root1 = sqrt(1.0 - damage[0])
        var root2 = sqrt(1.0 - damage[1])
        return [
            E1 * (1.0 - damage[0]),
            self.nu21 * E1 * root1 * root2,
            0.0,
            self.nu12 * E2 * root1 * root2,
            E2 * (1.0 - damage[1]),
            0.0,
            0.0,
            0.0,
            self.G12 * (1.0 - damage[2]),
        ]


def _positive_root(a: Float64, b: Float64, c: Float64) -> Float64:
    var discriminant = b * b - 4.0 * a * c
    if abs(a) > 1.0e-50 and discriminant >= 0.0:
        return (-b + sqrt(discriminant)) / (2.0 * a)
    return -c / (b + 1.0e-10)


def _max_damage(value: Float64) -> Float64:
    return 0.999 if value >= 1.0 else value


def _stress(strain: _Vector, tangent: Array[Float64, 9]) -> _Vector:
    return [
        tangent[0] * strain[0] + tangent[1] * strain[1],
        tangent[3] * strain[0] + tangent[4] * strain[1],
        tangent[8] * strain[2],
        0.0,
    ]


struct VonPapaDamageState(ImplicitlyCopyable):
    var strain: _Vector
    var damage: _Vector
    var permanent: _Vector
    var permanent_derivative: _Vector
    var modes: _History
    var damage_derivative: _History
    var stress_extrema: _History
    var effective_extrema: _History
    var jump: _Jump

    def __init__(out self):
        self.strain = _Vector(0.0)
        self.damage = _Vector(0.0)
        self.permanent = _Vector(0.0)
        self.permanent_derivative = _Vector(0.0)
        self.modes = _History(0.0)
        self.damage_derivative = _History(0.0)
        self.stress_extrema = _History(0.0)
        self.effective_extrema = _History(0.0)
        self.jump = _Jump(0)

    def commit(mut self, mat: VonPapaDamageDefinition):
        var stress = _stress(self.strain - self.permanent, mat.tangent(self.damage))
        var effective = stress / (1.0 - self.damage)
        var a = _Vector(
            1.0 / (mat.Xt * mat.Xc) * pow(effective[0], 2.0),
            1.0 / (mat.Yt * mat.Yc) * pow(effective[1], 2.0),
            1.0 / pow(mat.S, 2.0) * pow(effective[2], 2.0),
            0.0,
        )
        var b = _Vector(
            (1.0 / mat.Xt - 1.0 / mat.Xc) * effective[0],
            (1.0 / mat.Yt - 1.0 / mat.Yc) * effective[1],
            0.0,
            0.0,
        )
        var residual = _Vector(
            b[1] + a[1] + a[2] - 1.0,
            b[0] + a[0] + a[2] - 1.0,
            (1.0 / mat.Xt - 1.0 / mat.Xc) * stress[0] / (1.0 - self.damage[0])
            + (1.0 / mat.Yt - 1.0 / mat.Yc) * stress[1] / (1.0 - self.damage[1])
            + a[0]
            + a[1]
            - 1.0,
            0.0,
        )
        var tension = _Vector(mat.Xt, mat.Yt, mat.S, 1.0)
        var compression = _Vector(mat.Xc, mat.Yc, mat.S, 1.0)
        for i in range(3):
            var root = _positive_root(a[i], b[i], residual[i])
            if stress[i] > self.stress_extrema[2 * i]:
                self._extreme(i, 2 * i, stress[i], tension[i], root)
            if stress[i] < self.stress_extrema[2 * i + 1]:
                self._extreme(i, 2 * i + 1, stress[i], compression[i], root)

    def _extreme(
        mut self,
        direction: Int,
        mode: Int,
        stress: Float64,
        strength: Float64,
        root: Float64,
    ):
        self.stress_extrema[mode] = stress
        var uniaxial = 1.0
        var multiaxial = 1.0
        if self.damage[direction] < 1.0:
            uniaxial = abs(stress) / ((1.0 - self.damage[direction]) * strength)
            multiaxial = 1.0 / root
        self.effective_extrema[mode] = _max_damage(multiaxial / (1.0 + multiaxial - uniaxial))

    def calculate_jump(mut self, mat: VonPapaDamageDefinition, increment: Float64):
        self.damage_derivative = _History(0.0)
        var max_int = 2147483647
        var candidates = SIMD[DType.int, 8](0)
        for i in range(6):
            var stress_range = self.effective_extrema[i]
            if self.stress_extrema[i] == 0.0 or not (stress_range > 0.0):
                continue
            if self.modes[i] >= 1.0:
                candidates[i] = max_int
                continue
            var compression = i % 2 == 1
            var current = self.modes[i]
            var opposing = self.modes[i - 1 if compression else i + 1]
            var coupling = 1.0 + opposing * opposing
            if i < 4:
                coupling += self.damage[2] * self.damage[2]
            var eps = 1.0e-4 if i == 4 else 0.0
            var scale = sqrt(stress_range + eps) * coupling
            if i >= 4:
                scale = sqrt(stress_range + eps) * 2.0 * coupling
            var exponent = -mat.c2 * current / scale
            if exponent < log(1.0e-280):
                exponent = log(1.0e-280)
            var derivative = mat.c1 * coupling * stress_range * exp(exponent)
            if i < 4:
                var divisor = 1.0
                if compression:
                    derivative = pow(
                        derivative, 1.0 + 2.0 * exp(-mat.c6 * opposing - self.damage[2])
                    )
                    divisor = 3.0
                var root = sqrt(opposing)
                derivative += (
                    mat.c3
                    * current
                    * stress_range
                    * stress_range
                    * (
                        1.0
                        + root * exp(mat.c8 * root) / (1.0 + exp(-mat.c5 * (stress_range - mat.c7)))
                    )
                    * (1.0 + exp(mat.c5 * (stress_range - mat.c4) / divisor))
                )
            self.damage_derivative[i] = derivative
            var candidate = increment / derivative
            candidates[i] = max_int if candidate > Float64(max_int) else Int(candidate)
        var shear_rate = max(self.damage_derivative[4], self.damage_derivative[5])
        for i in range(3):
            self.jump[i] = candidates[2 * i] if candidates[2 * i] != 0 else candidates[2 * i + 1]
        for i in range(2):
            self.permanent_derivative[i] = (
                mat.c9 * self.strain[i] * shear_rate if self.stress_extrema[2 * i] > 0.0 else 0.0
            )

    def advance(mut self, mat: VonPapaDamageDefinition, cycles: Int):
        for i in range(6):
            self.modes[i] = _max_damage(self.modes[i] + self.damage_derivative[i] * Float64(cycles))
        # The observable stress does not subtract the permanent strain.
        var stress = _stress(self.strain, mat.tangent(self.damage))
        self.damage[0] = _max_damage(
            self.modes[0] + (1.0 if stress[0] >= 0.0 else mat.b) * self.modes[1]
        )
        self.damage[1] = _max_damage(
            self.modes[2] + (1.0 if stress[1] >= 0.0 else mat.b) * self.modes[3]
        )
        self.damage[2] = _max_damage(self.modes[4] + self.modes[5])
        self.permanent += self.permanent_derivative * Float64(cycles)

    def reset_extrema(mut self):
        self.stress_extrema = _History(0.0)

    def stress(self, mat: VonPapaDamageDefinition) -> _Vector:
        return _stress(self.strain, mat.tangent(self.damage))


def von_papa_definition(values: List[Float64]) -> VonPapaDamageDefinition:
    return VonPapaDamageDefinition(
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
        values[9],
        values[10],
        values[11],
        values[12],
        values[13],
        values[14],
        values[15],
        values[16],
        values[17],
        values[18],
        values[19],
        values[20],
    )


def von_papa_parameter(name: String) -> Bool:
    return name in ["calculateNJUMP", "advanceDamageState", "resetMaxStress"]


@fieldwise_init
struct VonPapaPoint(ImplicitlyCopyable, Movable):
    var definition: VonPapaDamageDefinition
    var state: VonPapaDamageState

    def update(mut self, name: String, value: Float64):
        if name == "calculateNJUMP":
            self.state.calculate_jump(self.definition, Float64(Int(value)))
        elif name == "advanceDamageState":
            self.state.advance(self.definition, Int(value))
        else:
            self.state.reset_extrema()
