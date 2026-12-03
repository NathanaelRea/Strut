from std.collections import Array
from std.math import sqrt
from materials.multi_yield import SoilTangent

comptime ManzariVector = SIMD[DType.float64, 8]
comptime _ZERO = ManzariVector(0.0)
comptime _IDENTITY = ManzariVector(1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
comptime _CONTRAVARIANT = ManzariVector(1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.0, 0.0)
comptime _COVARIANT = ManzariVector(1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.0, 0.0)
comptime _ROOT_TWO_THIRDS = 0.816496580927726
comptime _THIRD = 1.0 / 3.0
comptime _TWO_THIRDS = 2.0 / 3.0
comptime _SMALL = 1.0e-10


def _trace(a: ManzariVector) -> Float64:
    return a[0] + a[1] + a[2]


def _dev(a: ManzariVector) -> ManzariVector:
    return a - (_THIRD * _trace(a)) * _IDENTITY


def _dot(a: ManzariVector, b: ManzariVector) -> Float64:
    var sum = 0.0
    for i in range(6):
        var product = a[i] * b[i]
        sum += product if i < 3 else product + product
    return sum


def _mixed(a: ManzariVector, b: ManzariVector) -> Float64:
    var sum = 0.0
    for i in range(6):
        sum += a[i] * b[i]
    return sum


def _norm(a: ManzariVector) -> Float64:
    return sqrt(_dot(a, a))


def _symmetric_product(a: ManzariVector, b: ManzariVector) -> ManzariVector:
    return ManzariVector(
        a[0] * b[0] + a[3] * b[3] + a[5] * b[5],
        a[3] * b[3] + a[1] * b[1] + a[4] * b[4],
        a[5] * b[5] + a[4] * b[4] + a[2] * b[2],
        0.5 * (a[0] * b[3] + a[3] * b[0] + a[3] * b[1] + a[1] * b[3] + a[5] * b[4] + a[4] * b[5]),
        0.5 * (a[3] * b[5] + a[5] * b[3] + a[1] * b[4] + a[4] * b[1] + a[4] * b[2] + a[2] * b[4]),
        0.5 * (a[0] * b[5] + a[5] * b[0] + a[3] * b[4] + a[4] * b[3] + a[5] * b[2] + a[2] * b[5]),
        0.0,
        0.0,
    )


@fieldwise_init
struct SAniSandMemoryParameters(ImplicitlyCopyable, Movable):
    var shrinkage: Float64
    var cyclic_hardening: Float64
    var cyclic_dilatancy: Float64


@fieldwise_init
struct RambergOsgoodParameters(ImplicitlyCopyable, Movable):
    var modulus_coefficient: Float64
    var modulus_ratio: Float64
    var reference_strain: Float64
    var exponent: Float64

    def maximum_shear(
        self, pressure: Float64, atmospheric_pressure: Float64, void_ratio: Float64
    ) -> Float64:
        return (
            self.modulus_coefficient
            * atmospheric_pressure
            / (0.3 + 0.7 * void_ratio * void_ratio)
            * sqrt(pressure / atmospheric_pressure)
        )


@fieldwise_init
struct ManzariParameters(ImplicitlyCopyable, Movable):
    var shear_coefficient: Float64
    var poisson: Float64
    var initial_void_ratio: Float64
    var critical_ratio: Float64
    var compression_extension_ratio: Float64
    var critical_line_slope: Float64
    var critical_void_ratio: Float64
    var critical_line_exponent: Float64
    var atmospheric_pressure: Float64
    var yield_ratio: Float64
    var hardening: Float64
    var hardening_void_ratio: Float64
    var bounding_exponent: Float64
    var dilatancy: Float64
    var dilation_exponent: Float64
    var fabric_limit: Float64
    var fabric_rate: Float64
    var scheme: Int
    var tangent_type: Int
    var jacobian: Int
    var yield_tolerance: Float64
    var residual_tolerance: Float64
    var memory: Optional[SAniSandMemoryParameters]
    var ramberg_osgood: Optional[RambergOsgoodParameters]

    def pressure_min(self) -> Float64:
        return 1e-4 * self.atmospheric_pressure

    def residual_pressure(self) -> Float64:
        return 1e-2 * self.atmospheric_pressure


def manzari_parameters(data: Array[Float64, 23]) -> ManzariParameters:
    return ManzariParameters(
        data[0],
        data[1],
        data[2],
        data[3],
        data[4],
        data[5],
        data[6],
        data[7],
        data[8],
        data[9],
        data[10],
        data[11],
        data[12],
        data[13],
        data[14],
        data[15],
        data[16],
        Int(UInt8(Int(data[18]))),
        Int(UInt8(Int(data[19]))),
        Int(UInt8(Int(data[20]))),
        data[21],
        data[22],
        None,
        None,
    )


def manzari_ro_parameters(data: List[Float64]) -> ManzariParameters:
    var values = Array[Float64, 23](fill=0.0)
    values[0] = data[0]
    values[1] = data[1]
    for j in range(2, 18):
        values[j] = data[j + 3]
    values[18] = 2.0
    values[19] = 2.0
    values[20] = 1.0
    values[21] = 1e-7
    values[22] = 1e-7
    for j in range(22, len(data)):
        values[j - 4] = data[j]
    var parsed = manzari_parameters(values)
    parsed.ramberg_osgood = RambergOsgoodParameters(
        data[2], data[3], data[4], data[21] if len(data) > 21 else 2.0
    )
    return parsed^


@fieldwise_init
struct ManzariPoint(ImplicitlyCopyable, Movable):
    var sigma: ManzariVector
    var alpha: ManzariVector
    var fabric: ManzariVector
    var elastic_strain: ManzariVector


@fieldwise_init
struct _Moduli(ImplicitlyCopyable, Movable):
    var bulk: Float64
    var shear: Float64

    def tangent(self) -> SoilTangent:
        var result = SoilTangent(fill=0.0)
        var a = self.bulk + (4.0 * _THIRD) * self.shear
        var b = self.bulk - (2.0 * _THIRD) * self.shear
        for i in range(3):
            for j in range(3):
                result[6 * i + j] = a if i == j else b
            result[7 * (i + 3)] = self.shear
        return result

    def stress(self, strain: ManzariVector) -> ManzariVector:
        var out = _ZERO
        var a = self.bulk + (4.0 * _THIRD) * self.shear
        var b = self.bulk - (2.0 * _THIRD) * self.shear
        for i in range(3):
            for j in range(3):
                out[i] += strain[j] * (a if i == j else b)
            out[i + 3] = self.shear * strain[i + 3]
        return out

    def compliance(self, stress: ManzariVector) -> ManzariVector:
        var result = _ZERO
        var a = 1.0 / (9.0 * self.bulk) + 1.0 / (3.0 * self.shear)
        var b = 1.0 / (9.0 * self.bulk) - 1.0 / (6.0 * self.shear)
        for i in range(3):
            for j in range(3):
                result[i] += stress[j] * (a if i == j else b)
            result[i + 3] = stress[i + 3] / self.shear
        return result


def _matmul(a: SoilTangent, b: SoilTangent) -> SoilTangent:
    var result = SoilTangent(fill=0.0)
    for j in range(6):
        for k in range(6):
            for i in range(6):
                result[6 * i + j] += a[6 * i + k] * b[6 * k + j]
    return result
