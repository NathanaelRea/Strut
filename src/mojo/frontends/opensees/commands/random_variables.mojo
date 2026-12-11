"""Probability laws used by OpenSees reliability random-variable commands."""

from std.ffi import _Global, external_call
from std.math import sqrt
from std.pathlib import Path
from ..args import CommandArgs, expect
from ..reply import Reply

comptime PI = 3.141592653589793
comptime EULER = 0.57721566490153286061


def exp(x: Float64) -> Float64:
    return external_call["exp", Float64](x)


def log(x: Float64) -> Float64:
    return external_call["log", Float64](x)


def _power(x: Float64, y: Float64) -> Float64:
    return external_call["pow", Float64](x, y)


def _gamma(x: Float64) -> Float64:
    return external_call["tgamma", Float64](x)


def _harmonic(n: Float64) -> Float64:
    comptime ZETA3 = 1.2020569031595942854
    comptime ZETA5 = 1.0369277551433699263
    if n > 1.25:
        return (
            log(n)
            + EULER
            + 1 / (2 * n)
            - 1 / (12 * n * n)
            + 1 / (120 * n**4)
            - 1 / (252 * n**6)
        )
    if n > 0.8:
        var h = n - 1
        return 1 + (1 - ZETA3) * h**2 + (PI**4 / 90 - 1) * h**3 + (1 - ZETA5) * h**4
    if n > 0.2:
        var h = n - 0.5
        return (
            2
            + 2 * (1 - 2 * n) ** 2
            + (PI**2 / 2 - 4) * h
            + (PI**4 / 6 - 16) * h**3
            + 32 * h**4
            - log(4.0)
            - (1 - 2 * n) ** 2 * ZETA3
            - 31 * h**4 * ZETA5
        )
    return PI**2 * n / 6 + PI**4 * n**3 / 90 - ZETA3 * n**2 - ZETA5 * n**4


def _fit_shape(mean: Float64, stdv: Float64, largest: Bool) -> Float64:
    var c = 1 + (stdv / mean) ** 2
    var k = log(1 / (c - 1))
    var previous_change = 10.0
    var sign = -1.0 if largest else 1.0
    for _ in range(100):
        var t = sign / k
        var change = (sign * c * _gamma(t) ** 2 - 2 * k * _gamma(2 * t)) / (
            2 * _gamma(2 * t + 1) * (_harmonic(2 * t) - _harmonic(t))
        )
        k -= change
        if abs(change) <= 1e-8:
            return k
        if abs(change) > previous_change:
            break
        previous_change = abs(change)
    var left = 2.05 if largest else 0.05
    var right = 1000.0
    for _ in range(100):
        k = 0.5 * (left + right)
        var t = sign / k
        var residual = _gamma(1 + 2 * t) / _gamma(1 + t) ** 2 - c
        if abs(residual) < 1e-8 or 0.5 * (right - left) < 1e-8:
            break
        var tl = sign / left
        var left_residual = _gamma(1 + 2 * tl) / _gamma(1 + tl) ** 2 - c
        if residual * left_residual > 0:
            left = k
        else:
            right = k
    return k


def _normal_cdf(x: Float64) -> Float64:
    return 0.5 * (1 + external_call["erf", Float64](x * (1.0 / sqrt(2.0))))


def _empty_normal_pdf_scale() -> Optional[Float64]:
    return None


# OpenSees initializes the PDF prefactor once for all NormalRV objects.
comptime _normal_pdf_scale = _Global[
    StorageType=Optional[Float64], name="StrutNormalPDFScale", init_fn=_empty_normal_pdf_scale
]


def normal_pdf(deviation: Float64, standardized: Float64) raises -> Float64:
    var prefactor = _normal_pdf_scale.get_or_create_ptr()
    if not prefactor[]:
        prefactor[] = 1.0 / (deviation * sqrt(2.0 * PI))
    return prefactor[].value() * exp(-0.5 * standardized * standardized)


def _normal_quantile(probability: Float64) -> Float64:
    if probability != probability:
        # RandomVariable::inverseErrorFunction returns zero on NaN.
        return 0.0
    var p = probability
    if p <= 0.0:
        p = 4.440892098500626e-16
    elif p >= 1.0:
        p = 1.0 - 4.440892098500626e-16
    var y = 2.0 * p - 1.0
    var x: Float64
    if abs(y) <= 0.7:
        var z = y * y
        x = (
            y
            * (((0.140543331 * z + 0.914624893) * z - 1.645349621) * z + 0.886226899)
            / ((((0.012229801 * z - 0.329097515) * z + 1.442710462) * z - 2.118377725) * z + 1)
        )
    elif abs(y) < 1.0:
        var z = sqrt(-log((1 - abs(y)) * 0.5))
        x = (((1.641345311 * z + 3.429567803) * z - 1.624906493) * z - 1.970840454) / (
            (1.637067800 * z + 3.543889200) * z + 1
        )
        if y < 0.0:
            x = -x
    else:
        return -1.7976931348623157e308 * sqrt(2.0) if y < 0.0 else 1.7976931348623157e308 * sqrt(
            2.0
        )
    for _ in range(2):
        x -= (external_call["erf", Float64](x) - y) / (2.0 / sqrt(PI) * exp(-x * x))
    return sqrt(2.0) * x


# Pinned GammaRV::getInverseCDFvalue initializes its normal starting distribution once.
def _empty_gamma_seed() -> Optional[SIMD[DType.float64, 2]]:
    return None


comptime gamma_seed = _Global[
    StorageType=Optional[SIMD[DType.float64, 2]],
    name="StrutGammaRVInverseStart",
    init_fn=_empty_gamma_seed,
]


def _gamma_cdf(shape: Float64, x: Float64) -> Float64:
    if x <= 0.0:
        return 0.0
    if x < shape + 1 and shape != 0.0:
        var a = shape
        var term = 1.0
        var total = term
        while abs(term) >= 1e-12 * abs(total):
            a += 1
            term = x * term / a
            total += term
        return min(1.0, total * exp(-x + shape * log(x) - log(_gamma(shape + 1))))
    var a0 = 1.0
    var a1 = x
    var b0 = 0.0
    var b1 = 1.0
    var scale = 1.0 / x
    var ratio = scale
    var previous = 0.0
    var n = 1.0
    while abs(ratio - previous) >= 1e-12 * abs(ratio):
        previous = ratio
        a0 = (a1 + a0 * (n - shape)) * scale
        b0 = (b1 + b0 * (n - shape)) * scale
        var factor = n * scale
        a1 = x * a0 + factor * a1
        b1 = x * b0 + factor * b1
        scale = 1.0 / a1
        ratio = b1 * scale
        n += 1
    return 1 - exp(-x + shape * log(x) - log(_gamma(shape))) * ratio


def _gamma_pdf(shape: Float64, rate: Float64, x: Float64) -> Float64:
    if x <= 0.0:
        return 0.0
    return rate * _power(rate * x, shape - 1) * exp(-rate * x) / _gamma(shape)


def _gamma_quantile(shape: Float64, rate: Float64, p: Float64, chi_square: Bool) raises -> Float64:
    var initial = shape / rate
    if not chi_square:
        var seed = gamma_seed.get_or_create_ptr()
        if not seed[]:
            seed[] = SIMD[DType.float64, 2](initial, sqrt(shape) / rate)
        var distribution = seed[].value()
        initial = distribution[0] + distribution[1] * _normal_quantile(p)
    var x = initial
    if not chi_square and p <= 0.001:
        var left = 0.1
        var right = 2.5 * initial
        for _ in range(50):
            x = (left + right) / 2
            var residual = _gamma_cdf(shape, rate * x) - p
            if abs(residual) < 1e-6 or (right - left) / 2 < 1e-6:
                return x
            if (_gamma_cdf(shape, rate * left) - p) * residual > 0:
                left = x
            else:
                right = x
        return x
    var change = initial
    for _ in range(50 if chi_square else 49):
        if not chi_square and not (abs(change / initial) > 1e-6):
            return x
        change = (_gamma_cdf(shape, rate * x) - p) / _gamma_pdf(shape, rate, x)
        x -= change
        if chi_square and abs(_gamma_cdf(shape, rate * x) - p) < 1e-7:
            return x
    return 0.0 if chi_square else x


def _log_beta(q: Float64, r: Float64) -> Float64:
    return log(_gamma(q)) + log(_gamma(r)) - log(_gamma(q + r))


def _beta_cdf(var q: Float64, var r: Float64, var x: Float64) -> Float64:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    var complement = x > (q + 1) / (q + r + 2)
    if complement:
        x = 1 - x
        swap(q, r)
    var front = exp(log(x) * q + log(1 - x) * r - _log_beta(q, r)) / q
    var fraction = 1.0
    var c = 1.0
    var d = 0.0
    for i in range(201):
        var m = Float64(i // 2)
        var numerator = 1.0
        if i > 0 and i % 2 == 0:
            numerator = m * (r - m) * x / ((q + 2 * m - 1) * (q + 2 * m))
        elif i % 2:
            numerator = -(q + m) * (q + r + m) * x / ((q + 2 * m) * (q + 2 * m + 1))
        d = 1 + numerator * d
        d = 1 / (1e-30 if abs(d) < 1e-30 else d)
        c = 1 + numerator / c
        if abs(c) < 1e-30:
            c = 1e-30
        var change = c * d
        fraction *= change
        if abs(1 - change) < 1e-8:
            var value = front * (fraction - 1)
            return 1 - value if complement else value
    return 1.0 if complement else 0.0


def _beta_quantile(a: Float64, b: Float64, q: Float64, r: Float64, p: Float64) -> Float64:
    var width = b - a
    var x = (a * r + b * q) / (q + r)
    var h = width / (q + r) * sqrt(q * r / (q + r + 1)) / 200
    for _ in range(100):
        var residual = p - _beta_cdf(q, r, (x - a) / width)
        var derivative = (p - _beta_cdf(q, r, (x + h - a) / width) - residual) / h
        if abs(derivative) < 1e-15:
            var left = a
            var right = b
            var left_residual = p
            for _ in range(200):
                var middle = (left + right) / 2
                var middle_residual = p - _beta_cdf(q, r, (middle - a) / width)
                if abs(middle_residual) < 1e-6:
                    return middle
                if middle_residual * left_residual < 0:
                    right = middle
                else:
                    left = middle
                    left_residual = middle_residual
        else:
            x -= residual / derivative
            if abs(p - _beta_cdf(q, r, (x - a) / width)) < 1e-6:
                return x
    return 0.0


struct RandomVariable(Copyable, Movable):
    var kind: String
    var a: Float64
    var b: Float64
    var location: Float64
    var beta_shape: SIMD[DType.float64, 2]
    var negative: Bool
    var value: Float64
    var start_value: Float64
    var index: Int

    def __init__[A: CommandArgs](out self, args: A, index: Int) raises:
        var n = args.count()
        expect(n >= 3, "randomVariable expects a tag and distribution")
        self.index = index
        self.kind = args.word(2)
        self.a = 0.0
        self.b = 1.0
        self.location = 0.0
        self.beta_shape = SIMD[DType.float64, 2](0.0)
        self.negative = False
        self.value = 0.0
        self.start_value = 0.0
        var mean = 0.0
        var stdv = 1.0
        var start: Optional[Float64] = None
        var values = List[Float64]()
        var i = 3
        while i < n:
            var option = args.word(i)
            i += 1
            if option == "-parameters":
                while i < n:
                    try:
                        values.append(args.number(i))
                    except:
                        break
                    i += 1
            elif option in ["-mean", "-stdv", "-startPoint"]:
                var value = args.number(i)
                i += 1
                if option == "-mean":
                    mean = value
                elif option == "-stdv":
                    stdv = value
                else:
                    start = value
            else:
                raise Error("unsupported randomVariable option " + option)
        if self.kind not in [
            "gamma",
            "chiSquare",
            "beta",
            "normal",
            "lognormal",
            "uniform",
            "laplace",
            "exponential",
            "shiftedExponential",
            "rayleigh",
            "shiftedRayleigh",
            "gumbel",
            "type1LargestValue",
            "type1SmallestValue",
            "pareto",
            "type3SmallestValue",
            "weibull",
            "type2LargestValue",
        ]:
            raise Error("unsupported randomVariable distribution " + self.kind)
        if len(values):
            var count = 1 if self.kind in ["exponential", "rayleigh", "chiSquare"] else 2
            if self.kind == "type3SmallestValue":
                count = 3
            if self.kind == "beta":
                count = 4
            expect(len(values) == count, "wrong distribution parameter count")
            self.a = values[0]
            self.b = values[1] if count >= 2 else 0.0
            if count == 4:
                self.beta_shape = SIMD[DType.float64, 2](values[2], values[3])
            if count == 3:
                self.location = self.a
                self.a = self.b - self.location
                self.b = values[2]
            if self.kind == "lognormal":
                self.negative = self.a < 0.0
                self.a = abs(self.a)
        elif self.kind in ["gumbel", "type1LargestValue", "type1SmallestValue"]:
            self.b = PI / (sqrt(6.0) * stdv)
            self.a = (
                mean + EULER / self.b if self.kind
                == "type1SmallestValue" else mean - EULER / self.b
            )
        elif self.kind in ["weibull", "type2LargestValue"]:
            var largest = self.kind == "type2LargestValue"
            self.b = _fit_shape(mean, stdv, largest)
            self.a = mean / _gamma(1 + (-1.0 if largest else 1.0) / self.b)
        elif self.kind == "gamma":
            self.a = (mean / stdv) * (mean / stdv)
            self.b = mean / (stdv * stdv)
        elif self.kind == "chiSquare":
            self.a = mean
        elif self.kind == "normal":
            self.a = mean
            self.b = stdv
        elif self.kind == "uniform":
            self.a = mean - sqrt(3.0) * stdv
            self.b = mean + sqrt(3.0) * stdv
        elif self.kind == "lognormal":
            self.b = sqrt(log(1 + (stdv / mean) * (stdv / mean)))
            self.a = log(abs(mean)) - 0.5 * self.b * self.b
            self.negative = mean < 0
        elif self.kind == "laplace":
            self.a = mean
            self.b = sqrt(2.0) / stdv
        elif self.kind == "exponential":
            self.a = 1.0 / mean
            self.b = 0.0
        elif self.kind == "shiftedExponential":
            self.a = 1.0 / stdv
            self.b = mean - stdv
        elif self.kind == "shiftedRayleigh":
            self.a = 2.0 * stdv / sqrt(4.0 - PI)
            self.b = mean - stdv * sqrt(PI) / sqrt(4.0 - PI)
        else:
            raise Error(self.kind + " requires -parameters")
        self.value = start.or_else(self.mean())
        self.start_value = self.value

    def mean(self) -> Float64:
        if self.kind == "beta":
            var q = self.beta_shape[0]
            var r = self.beta_shape[1]
            return (self.a * r + self.b * q) / (q + r)
        if self.kind == "gamma":
            return self.a / self.b
        if self.kind == "chiSquare":
            return self.a
        if self.kind in ["gumbel", "type1LargestValue", "type1SmallestValue"]:
            return (
                self.a - EULER / self.b if self.kind
                == "type1SmallestValue" else self.a + EULER / self.b
            )
        if self.kind == "pareto":
            return self.a * self.b / (self.a - 1)
        if self.kind in ["weibull", "type2LargestValue", "type3SmallestValue"]:
            var t = (-1.0 if self.kind == "type2LargestValue" else 1.0) / self.b
            return self.location + self.a * _gamma(1 + t)
        if self.kind in ["normal", "laplace"]:
            return self.a
        if self.kind == "uniform":
            return 0.5 * (self.a + self.b)
        if self.kind == "lognormal":
            var m = exp(self.a + 0.5 * self.b * self.b)
            return -m if self.negative else m
        if self.kind in ["rayleigh", "shiftedRayleigh"]:
            return self.b + 0.5 * self.a * sqrt(PI)
        return self.b + 1.0 / self.a

    def stdv(self) -> Float64:
        if self.kind == "beta":
            var q = self.beta_shape[0]
            var r = self.beta_shape[1]
            return (self.b - self.a) / (q + r) * sqrt(q * r / (q + r + 1))
        if self.kind == "gamma":
            return sqrt(self.a) / self.b
        if self.kind == "chiSquare":
            return sqrt(2 * self.a)
        if self.kind in ["gumbel", "type1LargestValue", "type1SmallestValue"]:
            return PI / (sqrt(6.0) * self.b)
        if self.kind == "pareto":
            return sqrt(self.a / (self.a - 2)) * self.b / (self.a - 1)
        if self.kind in ["weibull", "type2LargestValue", "type3SmallestValue"]:
            var t = (-1.0 if self.kind == "type2LargestValue" else 1.0) / self.b
            return self.a * sqrt(_gamma(1 + 2 * t) - _gamma(1 + t) ** 2)
        if self.kind == "normal":
            return self.b
        if self.kind == "uniform":
            return (self.b - self.a) / (2.0 * sqrt(3.0))
        if self.kind == "lognormal":
            return abs(self.mean()) * sqrt(exp(self.b * self.b) - 1)
        if self.kind == "laplace":
            return sqrt(2.0) / self.b
        if self.kind in ["rayleigh", "shiftedRayleigh"]:
            return 0.5 * self.a * sqrt(4.0 - PI)
        return 1.0 / self.a

    def to_standard_normal(self, value: Float64) raises -> Float64:
        if self.kind == "normal":
            return (value - self.a) / self.b
        if self.kind == "lognormal":
            var standardized = (log(abs(value)) - self.a) / self.b
            return -standardized if self.negative else standardized
        return _normal_quantile(self.evaluate("getCDF", value))

    def cdf_moment_derivative(self, x: Float64, wrt_std: Bool) raises -> Float64:
        var mu = self.mean()
        var sigma = self.stdv()
        var pdf = self.evaluate("getPDF", x)
        if self.kind in ["normal", "shiftedExponential", "gumbel", "uniform"]:
            return -pdf * ((x - mu) / sigma if wrt_std else 1.0)
        if self.kind == "lognormal":
            var denom = mu * mu + sigma * sigma
            var dlambda = (
                -sigma / denom if wrt_std else (mu * mu + 2 * sigma * sigma) / (mu * denom)
            )
            var dzeta = (
                sigma / (denom * self.b) if wrt_std else -sigma * sigma / (mu * denom * self.b)
            )
            return -x * pdf * (dlambda + (log(x) - self.a) * dzeta / self.b)
        if self.kind == "weibull":
            var h = (sigma if wrt_std else mu) / 1000
            var new_mu = mu if wrt_std else mu + h
            var new_sigma = sigma + h if wrt_std else sigma
            var shape = _fit_shape(new_mu, new_sigma, False)
            var scale = new_mu / _gamma(1 + 1.0 / shape)
            return (
                x
                * pdf
                * ((self.a - scale) / self.a + log(x / self.a) * (shape - self.b) / self.b)
                / h
            )
        if self.kind == "type2LargestValue":
            # The release inherits the default zero parameter sensitivities for this distribution.
            return 0.0
        raise Error("unsupported FORM sensitivity for " + self.kind)

    def from_standard_normal(self, u: Float64, nataf: Bool = False) raises -> Float64:
        if self.kind == "normal":
            return u * self.b + self.a
        if self.kind == "lognormal":
            if (nataf and self.negative) or self.b < 0.0:
                return -exp(-u * self.b + self.a)
            return exp(u * self.b + self.a)
        return self.evaluate("getInverseCDF", _normal_cdf(u))

    def evaluate(self, operation: String, x: Float64) raises -> Float64:
        var inverse = operation == "getInverseCDF"
        var pdf = operation == "getPDF"
        if self.kind in ["gamma", "chiSquare"]:
            var chi = self.kind == "chiSquare"
            var shape = self.a * 0.5 if chi else self.a
            var rate = 0.5 if chi else self.b
            if inverse:
                return _gamma_quantile(shape, rate, x, chi)
            return _gamma_pdf(shape, rate, x) if pdf else _gamma_cdf(shape, rate * x)
        if self.kind == "beta":
            var q = self.beta_shape[0]
            var r = self.beta_shape[1]
            if inverse:
                return _beta_quantile(self.a, self.b, q, r, x)
            if pdf:
                if x < self.a or x > self.b or (q < 1 and x == self.a) or (r < 1 and x == self.b):
                    return 0.0
                return (
                    _power(x - self.a, q - 1)
                    * _power(self.b - x, r - 1)
                    / (exp(_log_beta(q, r)) * _power(self.b - self.a, q + r - 1))
                )
            return _beta_cdf(q, r, (x - self.a) / (self.b - self.a))
        if self.kind in ["gumbel", "type1LargestValue", "type1SmallestValue"]:
            var smallest = self.kind == "type1SmallestValue"
            var sign = 1.0 if smallest else -1.0
            if inverse:
                var p = 1.0 - x if smallest else x
                return (self.b * self.a + sign * log(-log(p))) / self.b
            var z = sign * self.b * (x - self.a)
            if pdf:
                return self.b * exp(z - exp(z))
            var tail = exp(-exp(z))
            return 1.0 - tail if smallest else tail
        if self.kind == "pareto":
            if inverse:
                return (
                    _power((1.0 - x) / _power(self.b, self.a), -1.0 / self.a) if self.a > 0 else 0.0
                )
            if x < self.b:
                return 0.0
            var ratio = self.b / x
            return self.a / self.b * _power(ratio, self.a + 1) if pdf else 1 - _power(ratio, self.a)
        if self.kind in ["weibull", "type2LargestValue", "type3SmallestValue"]:
            var largest = self.kind == "type2LargestValue"
            if inverse:
                var p = x if largest else 1.0 - x
                var exponent = (-1.0 if largest else 1.0) / self.b
                return self.location + self.a * _power(-log(p), exponent)
            if x <= self.location:
                return 0.0
            var ratio = self.a / (x - self.location) if largest else (x - self.location) / self.a
            var tail = exp(-(_power(ratio, self.b)))
            if pdf:
                return self.b / self.a * _power(ratio, self.b + (1.0 if largest else -1.0)) * tail
            return tail if largest else 1.0 - tail
        if self.kind == "normal":
            if inverse:
                return self.a + self.b * _normal_quantile(x)
            var z = (x - self.a) / self.b
            return normal_pdf(self.b, z) if pdf else _normal_cdf(z)
        if self.kind == "uniform":
            if inverse:
                return self.a + x * (self.b - self.a)
            if pdf:
                return 1.0 / (self.b - self.a) if self.a <= x <= self.b else 0.0
            return min(1.0, max(0.0, (x - self.a) / (self.b - self.a)))
        if self.kind == "lognormal":
            if inverse:
                var p = 1.0 - x if self.negative else x
                var v = exp(self.a + self.b * _normal_quantile(p))
                return -v if self.negative else v
            var v = -x if self.negative else x
            var cdf = 0.0
            if v > 0:
                var z = (log(v) - self.a) / self.b
                if pdf:
                    return exp(-0.5 * z * z) / (sqrt(2.0 * PI) * self.b * v)
                cdf = _normal_cdf(z)
            elif pdf:
                return 0.0
            return 1.0 - (1.0 - cdf) if self.negative else cdf
        if self.kind == "laplace":
            if inverse:
                return (
                    self.a + log(2 * x) / self.b if x < 0.5 else self.a - log(2 * (1 - x)) / self.b
                )
            var tail = 0.5 * exp(-self.b * abs(x - self.a))
            return self.b * tail if pdf else (tail if x < self.a else 1 - tail)
        var distance = x - self.b
        if self.kind in ["rayleigh", "shiftedRayleigh"]:
            if inverse:
                return self.b + self.a * sqrt(-log(1.0 - x))
            if distance <= 0.0:
                return 0.0
            var ratio = distance / self.a
            var tail = exp(-ratio * ratio)
            return 2.0 * distance / (self.a * self.a) * tail if pdf else 1.0 - tail
        if inverse:
            return self.b - log(1.0 - x) / self.a
        if distance < 0.0:
            return 0.0
        var tail = exp(-self.a * distance)
        return self.a * tail if pdf else 1.0 - tail


def reliability_start_point[
    A: CommandArgs
](mut variables: Dict[Int, RandomVariable], args: A, python: Bool) raises:
    expect(args.count() >= 2, "startPoint expects Mean, Origin or -file")
    var kind = args.word(1)
    if kind == "-file":
        expect(args.count() >= 3, "startPoint -file requires a filename")
        var contents = Path(args.word(2)).read_text()
        var values: List[Float64] = []
        for token in contents.split():
            try:
                values.append(Float64(String(token)))
            except:
                break
        expect(len(values) != 0 and len(values) == len(variables), "invalid startPoint file size")
        for tag in variables.keys():
            ref variable = variables[tag]
            # The pinned reader seeks after a failed extraction without
            # clearing failbit. Each subsequent read preserves the last value.
            variable.start_value = values[len(values) - 1]
        return
    expect(
        kind == "Mean" or kind == "Origin" or (python and kind == "Zero"),
        "invalid startPoint type",
    )
    for tag in variables.keys():
        ref variable = variables[tag]
        variable.start_value = variable.mean() if kind == "Mean" else 0.0


def reliability_random_generator[A: CommandArgs](args: A) raises -> UInt32:
    expect(args.count() >= 2, "randomNumberGenerator expects CStdLib")
    expect(args.word(1) == "CStdLib", "unsupported random number generator")
    var seed = UInt32(external_call["time", Int](Int(0)))
    external_call["srand", NoneType](seed)
    return seed


def rv_commands() -> List[String]:
    return [
        "randomVariable",
        "getRVTags",
        "getMean",
        "getStdv",
        "getPDF",
        "getCDF",
        "getInverseCDF",
    ]


def add_reliability_tag(mut slots: List[Optional[Int]], tag: Int):
    if 0 <= tag < len(slots) and not slots[tag]:
        slots[tag] = tag
        return
    for i in range(len(slots)):
        if not slots[i]:
            slots[i] = tag
            return


def reliability_tag_order(tags: List[Int]) -> List[Int]:
    # The release reinserts objects in slot order when its 256-slot array fills.
    var slots = List[Optional[Int]](length=256, fill=None)
    for i in range(len(tags)):
        if i == len(slots):
            var grown = List[Optional[Int]](length=2 * i, fill=None)
            for tag in slots:
                if tag:
                    add_reliability_tag(grown, tag.value())
            slots = grown^
        add_reliability_tag(slots, tags[i])
    var ordered: List[Int] = []
    for tag in slots:
        if tag:
            ordered.append(tag.value())
    return ordered^


def random_variable_command[
    A: CommandArgs
](mut variables: Dict[Int, RandomVariable], command: String, args: A) raises -> Reply:
    if command == "getRVTags":
        var tags = List[Int](length=len(variables), fill=0)
        for tag in variables.keys():
            tags[variables[tag].index] = tag
        return Reply(reliability_tag_order(tags))
    var tag = args.integer(1)
    if command == "randomVariable":
        expect(tag not in variables, "duplicate random variable")
        variables[tag] = RandomVariable(args, len(variables))
        return Reply()
    expect(tag in variables, "unknown random variable")
    ref rv = variables[tag]
    if command == "getRVValue":
        return Reply(rv.value)
    if command == "getMean":
        return Reply(rv.mean())
    if command == "getStdv":
        return Reply(rv.stdv())
    return Reply(rv.evaluate(command, args.number(2)))


@fieldwise_init
struct ReliabilityCorrelation(ImplicitlyCopyable):
    var first: Int
    var second: Int
    var coefficient: Float64


@fieldwise_init
struct ReliabilityLimitState(Copyable, Movable):
    var expression: String
    var gradients: Dict[Int, String]
    var index: Int


def reliability_definition_commands() -> List[String]:
    return ["correlate", "performanceFunction", "gradPerformanceFunction", "getLSFTags"]


struct ReliabilityTransformation(Movable):
    # OpenSees captures the number of random variables when creating the transformation.
    var count: Int
    var cholesky: List[List[Float64]]
    var correlations: List[ReliabilityCorrelation]
    var limit_states: Dict[Int, ReliabilityLimitState]

    def __init__(out self):
        self.count = -1
        self.cholesky = []
        self.correlations = []
        self.limit_states = {}

    def define[A: CommandArgs](mut self, command: String, args: A) raises -> Reply:
        if command == "getLSFTags":
            var tags: List[Int] = []
            for tag in self.limit_states.keys():
                tags.append(tag)
            sort(tags)
            return Reply(tags^)
        if command == "correlate":
            expect(
                args.count() >= 4, "correlate expects two random-variable tags and a coefficient"
            )
            self.correlations.append(
                ReliabilityCorrelation(args.integer(1), args.integer(2), args.number(3))
            )
            return Reply()
        var tag = args.integer(1)
        if command == "performanceFunction":
            expect(
                args.count() >= 3, "performanceFunction evaluation requires a function evaluator"
            )
            expect(tag not in self.limit_states, "duplicate performance function")
            self.limit_states[tag] = ReliabilityLimitState(args.word(2), {}, len(self.limit_states))
        else:
            expect(
                args.count() >= 4,
                "gradPerformanceFunction expects a function, variable and expression",
            )
            expect(tag in self.limit_states, "unknown performance function")
            self.limit_states[tag].gradients[args.integer(2)] = args.word(3)
        return Reply()

    def configure[A: CommandArgs](mut self, args: A, variables: Dict[Int, RandomVariable]) raises:
        expect(args.count() >= 2, "expected probability transformation type")
        var kind = args.word(1)
        expect(kind in ["AllIndependent", "Nataf"], "unsupported probability transformation")
        for i in range(2, args.count() - 1):
            if args.token(i) == "-print":
                _ = args.integer(i + 1)
        self.count = len(variables)
        self.cholesky = self.factor(variables) if kind == "Nataf" else []

    def factor(
        self,
        variables: Dict[Int, RandomVariable],
        perturbed_tag: Optional[Int] = None,
        mean_delta: Float64 = 0.0,
        std_delta: Float64 = 0.0,
    ) raises -> List[List[Float64]]:
        var count = len(variables)
        var factor: List[List[Float64]] = []
        for i in range(count):
            var row = List[Float64](length=count, fill=0.0)
            row[i] = 1.0
            factor.append(row^)
        for entry in self.correlations:
            expect(
                entry.first in variables and entry.second in variables,
                "unknown correlated random variable",
            )
            ref first = variables[entry.first]
            ref second = variables[entry.second]
            var cv1 = first.stdv() / first.mean()
            var cv2 = second.stdv() / second.mean()
            if perturbed_tag and entry.first == perturbed_tag.value():
                cv1 = (first.stdv() + std_delta) / (first.mean() + mean_delta)
            if perturbed_tag and entry.second == perturbed_tag.value():
                cv2 = (second.stdv() + std_delta) / (second.mean() + mean_delta)
            var rho = _nataf_correlation(first, second, entry.coefficient, cv1, cv2)
            if abs(rho) > 1.0:
                rho = -0.999999999 if rho < 0.0 else 0.999999999
            factor[first.index][second.index] = rho
            factor[second.index][first.index] = rho
        for i in range(count):
            for j in range(i + 1):
                var value = factor[i][j]
                for k in range(j):
                    value -= factor[i][k] * factor[j][k]
                if i == j:
                    expect(value > 0.0, "Nataf correlation matrix must be positive definite")
                    factor[i][j] = sqrt(value)
                else:
                    # DPOTRF scales each off-diagonal column by the reciprocal pivot.
                    factor[i][j] = value * (1.0 / factor[j][j])
        return factor^

    def apply[
        A: CommandArgs
    ](self, variables: Dict[Int, RandomVariable], args: A, python: Bool) raises -> Reply:
        expect(self.count >= 0, "probability transformation has not been set")
        var count = len(variables)
        var tags = List[Int](length=count, fill=0)
        for tag in variables.keys():
            tags[variables[tag].index] = tag
        var u = List[Float64](length=count, fill=0.0)
        if python:
            expect(
                args.count() == 1 + count or args.count() >= 1 + 2 * count,
                "incorrect number of u values or variable tags",
            )
            for i in range(count):
                u[i] = args.number(1 + i)
                if args.count() > 1 + count:
                    tags[i] = args.integer(1 + count + i)
                    expect(tags[i] in variables, "unknown random variable")
        else:
            expect(args.count() == 2, "transformUtoX expects a list of standard normal values")
            var values = args.list(1)
            if values.count() != count:
                return Reply()
            for i in range(count):
                u[i] = values.number(i)
        var result = List[Float64](length=count, fill=0.0)
        if len(self.cholesky) != 0:
            var ordered = List[Float64](length=count, fill=0.0)
            for i in range(count):
                ordered[variables[tags[i]].index] = u[i]
            for i in range(count):
                ref rv = variables[tags[i]]
                if rv.index < self.count:
                    var z = 0.0
                    for j in range(rv.index + 1):
                        z += self.cholesky[rv.index][j] * ordered[j]
                    result[i] = rv.from_standard_normal(z, nataf=True)
        else:
            for i in range(count):
                ref rv = variables[tags[i]]
                if rv.index < self.count:
                    result[i] = rv.from_standard_normal(u[i])
        return Reply(result^)


def _nataf_correlation(
    first: RandomVariable, second: RandomVariable, correlation: Float64, cv1: Float64, cv2: Float64
) raises -> Float64:
    if correlation == 0.0:
        return 0.0
    if first.kind == "lognormal" and second.kind == "lognormal":
        return log(1.0 + correlation * cv1 * cv2) / (
            sqrt(log(1.0 + cv1 * cv1)) * sqrt(log(1.0 + cv2 * cv2))
        )
    if first.kind == "normal":
        return _nataf_normal_pair(second, correlation, cv2)
    if second.kind == "normal":
        return _nataf_normal_pair(first, correlation, cv1)
    if first.kind == "uniform" and second.kind == "uniform":
        return correlation * (1.047 - 0.047 * correlation * correlation)
    if (first.kind == "lognormal" and second.kind == "uniform") or (
        first.kind == "uniform" and second.kind == "lognormal"
    ):
        var cv = cv1 if first.kind == "lognormal" else cv2
        return correlation * (
            1.019 + 0.014 * cv + 0.010 * correlation * correlation + 0.249 * cv * cv
        )
    if first.kind in ["type3SmallestValue", "weibull"] and second.kind in [
        "type3SmallestValue",
        "weibull",
    ]:
        var a = cv1
        var b = cv2
        return correlation * (
            1.063
            - 0.004 * correlation
            - 0.200 * (a + b)
            - 0.001 * correlation * correlation
            + 0.337 * (a * a + b * b)
            + 0.007 * (correlation * a + correlation * b)
            - 0.007 * a * b
        )
    if first.kind == "type2LargestValue" and second.kind == "type2LargestValue":
        var a = cv1
        var b = cv2
        var squares = a * a + b * b
        var cubes = a * a * a + b * b * b
        var total = a + b
        var product = a * b
        return correlation * (
            1.086
            + 0.054 * correlation
            + 0.104 * total
            - 0.055 * correlation * correlation
            + 0.662 * squares
            - 0.570 * correlation * total
            + 0.203 * product
            - 0.020 * correlation**3
            - 0.218 * cubes
            - 0.371 * correlation * squares
            + 0.257 * correlation * correlation * total
            + 0.141 * product * total
        )
    raise Error("unsupported Nataf correlation pair " + first.kind + "/" + second.kind)


def _nataf_normal_pair(rv: RandomVariable, correlation: Float64, cv: Float64) raises -> Float64:
    if rv.kind == "normal":
        return correlation
    if rv.kind == "lognormal":
        return correlation * cv / sqrt(log(1.0 + cv * cv))
    if rv.kind == "gamma":
        return correlation * (1.001 - 0.007 * cv + 0.118 * cv * cv)
    if rv.kind in ["exponential", "shiftedExponential"]:
        return 1.107 * correlation
    if rv.kind in ["rayleigh", "shiftedRayleigh"]:
        return 1.014 * correlation
    if rv.kind == "uniform":
        return 1.023 * correlation
    if rv.kind == "beta":
        var center = (rv.mean() - rv.a) / (rv.b - rv.a)
        var spread = rv.stdv() / (rv.b - rv.a)
        var rho = correlation
        return rho * (
            1.026
            + 0.001 * rho
            - 0.178 * center
            + 0.268 * spread
            - 0.001 * rho * rho
            + 0.178 * center * center
            - 0.679 * spread * spread
            - 0.003 * spread * rho
        )
    if rv.kind in ["type1LargestValue", "gumbel"]:
        return 1.031 * correlation
    if rv.kind == "type2LargestValue":
        return correlation * (1.030 + 0.238 * cv + 0.364 * cv * cv)
    if rv.kind in ["type3SmallestValue", "weibull"]:
        return correlation * (1.031 - 0.195 * cv + 0.328 * cv * cv)
    raise Error("unsupported Nataf correlation pair normal/" + rv.kind)
