from std.math import atan, ceil, log, log10
from dense_linalg import lu_factorize_into, lu_solve_into


@fieldwise_init
struct DampingFilter(ImplicitlyCopyable, Movable):
    var omega: Float64
    var beta: Float64


struct FrequencyDampingHistory(Copyable, Movable):
    var low_pass: List[Float64]
    var force: Float64

    def __init__(out self):
        self.low_pass = []
        self.force = 0.0

    def trial(
        self,
        filters: List[DampingFilter],
        stress: Float64,
        committed_stress: Float64,
        dt: Float64,
        factor: Float64,
    ) -> Tuple[Float64, Float64]:
        var force = 0.0
        var stiffness = 0.0
        for i in range(len(filters)):
            ref filter = filters[i]
            var gain = 4.0 * filter.beta / (2.0 + dt * filter.omega)
            force += gain * (committed_stress + stress - 2.0 * self.low_pass[i])
            stiffness += gain
        return (factor * (force - self.force), factor * stiffness)

    def commit(
        mut self,
        filters: List[DampingFilter],
        stress: Float64,
        committed_stress: Float64,
        dt: Float64,
        factor: Float64,
        before_activation: Bool,
        active: Bool,
    ):
        if not active:
            self.force = 0.0
            if before_activation:
                for i in range(len(filters)):
                    self.low_pass[i] = stress
            return
        self.force = self.trial(filters, stress, committed_stress, dt, factor)[0]
        for i in range(len(filters)):
            var step = dt * filters[i].omega
            self.low_pass[i] = (
                step / (2.0 + step) * (committed_stress + stress)
                + (2.0 - step) / (2.0 + step) * self.low_pass[i]
            )


def uniform_damping_filters(
    ratio: Float64, low: Float64, high: Float64
) raises -> List[DampingFilter]:
    if not (0.0 < low and low < high):
        raise Error("Uniform damping requires increasing positive frequencies")
    var two_pi = 6.28318530718
    var first = log10(low)
    var span = log10(high) - first
    var w1 = two_pi * low
    var w2 = two_pi * high
    for count in range(2, 102):
        var step = span / Float64(count - 1)
        var omega: List[Float64] = []
        var rhs: List[Float64] = []
        var psi: List[Float64] = []
        var matrix = List[List[Float64]](length=count, fill=List[Float64](length=count, fill=0.0))
        for i in range(count):
            var wc = two_pi * 10.0 ** (first + Float64(i) * step)
            var wc2 = wc * wc
            omega.append(wc)
            psi.append(wc * atan(wc * (w2 - w1) / (wc2 + w1 * w2)))
            rhs.append(wc * log((wc2 + w2 * w2) / (wc2 + w1 * w1)))
            matrix[i][i] = 2.0 * psi[i] - (
                2.0 * wc2 * w2 / (wc2 + w2 * w2) - 2.0 * wc2 * w1 / (wc2 + w1 * w1)
            )
        for i in range(count):
            var wi = omega[i]
            for j in range(i + 1, count):
                var wj = omega[j]
                var entry = 4.0 * wi * wj * (psi[i] - psi[j]) / (wi * wi - wj * wj)
                matrix[i][j] = entry
                matrix[j][i] = entry
        var permutation: List[Int] = []
        var work: List[Float64] = []
        var alpha: List[Float64] = []
        lu_factorize_into(matrix, permutation)
        lu_solve_into(matrix, permutation, rhs, work, alpha)
        var converged = True
        var sample_step = span / Float64(100 * count - 1)
        for i in range(100 * count):
            var w = two_pi * 10.0 ** (first + Float64(i) * sample_step)
            var estimate = 0.0
            for j in range(count):
                var relative = w / omega[j]
                estimate += alpha[j] * (2.0 * relative / (1.0 + relative * relative))
            if abs(estimate - 1.0) > 0.05:
                converged = False
                break
        if converged:
            var filters: List[DampingFilter] = []
            for i in range(count):
                filters.append(DampingFilter(omega[i], alpha[i] * (2.0 * ratio)))
            return filters^
    raise Error("Uniform damping filter fit did not converge")


def _urd_ordinate(curve: List[DampingFilter], log_frequency: Float64) -> Float64:
    var i = 0
    while i < len(curve) - 2 and log_frequency > curve[i + 1].omega:
        i += 1
    ref a = curve[i]
    ref b = curve[i + 1]
    var slope = (b.beta - a.beta) / (b.omega - a.omega)
    return slope * log_frequency + (a.beta - slope * a.omega)


def _filter_shape(omega: Float64, center: Float64) -> Float64:
    var ratio = omega / center
    return 2.0 * ratio / (1.0 + ratio * ratio)


def _urd_estimate(filters: List[DampingFilter], omega: Float64) -> Float64:
    var estimate = 0.0
    for filter in filters:
        estimate += filter.beta * _filter_shape(omega, filter.omega)
    return estimate


def _urd_passband_is_valid(
    filters: List[DampingFilter],
    samples: List[DampingFilter],
    tolerance: Float64,
) -> Bool:
    for sample in samples:
        var error = abs(_urd_estimate(filters, sample.omega) - sample.beta)
        var limit = tolerance * sample.beta if sample.beta > 0.005 else 0.0002
        if error > limit:
            return False
    return True


def _urd_stopbands_are_valid(
    filters: List[DampingFilter], first: DampingFilter, last: DampingFilter
) -> Bool:
    for i in range(1, 8):
        var divisor = Float64(1 << i)
        var low = _urd_estimate(filters, first.omega / divisor)
        var high = _urd_estimate(filters, last.omega * divisor)
        if low < 0.0 or low > first.beta or high < 0.0 or high > last.beta:
            return False
    return True


def _urd_fit(
    centers: List[DampingFilter], samples: List[DampingFilter], collocate: Bool
) -> List[DampingFilter]:
    var count = len(centers)
    var matrix = List[List[Float64]](length=count, fill=List[Float64](length=count, fill=0.0))
    var rhs = List[Float64](length=count, fill=0.0)
    var basis = List[Float64](length=count, fill=0.0)
    for i in range(len(samples)):
        ref sample = samples[i]
        for j in range(count):
            basis[j] = _filter_shape(sample.omega, centers[j].omega)
        if collocate:
            rhs[i] = sample.beta
            for j in range(count):
                matrix[i][j] = centers[j].beta * basis[j]
        else:
            for j in range(count):
                rhs[j] += basis[j] * sample.beta * centers[j].beta
                for k in range(count):
                    matrix[j][k] += basis[j] * basis[k] * centers[j].beta * centers[k].beta
    var permutation: List[Int] = []
    var work: List[Float64] = []
    var alpha: List[Float64] = []
    lu_factorize_into(matrix, permutation)
    lu_solve_into(matrix, permutation, rhs, work, alpha)
    var result: List[DampingFilter] = []
    for j in range(count):
        result.append(DampingFilter(centers[j].omega, alpha[j] * centers[j].beta))
    return result^


def user_defined_damping_filters(
    var curve: List[DampingFilter], tolerance: Float64, iterations: Int, print_fit: Bool
) raises -> List[DampingFilter]:
    if len(curve) < 2 or iterations < 1:
        raise Error("URD damping requires a frequency range and at least one fit iteration")
    for i in range(len(curve)):
        if not (curve[i].omega > 0.0 and curve[i].beta > 0.0):
            raise Error("URD damping frequencies and ratios must be positive")
        curve[i].omega = log10(curve[i].omega)
        var j = i
        while j > 0 and curve[j].omega < curve[j - 1].omega:
            var point = curve[j]
            curve[j] = curve[j - 1]
            curve[j - 1] = point
            j -= 1
    for i in range(1, len(curve)):
        if curve[i - 1].omega == curve[i].omega:
            raise Error("URD damping frequencies must be distinct")
    var two_pi = 6.28318530718
    var first = curve[0].omega
    var last = curve[len(curve) - 1].omega
    var sample_intervals = Int(ceil((last - first) / 0.005))
    var sample_step = (last - first) / Float64(sample_intervals)
    var samples: List[DampingFilter] = []
    var log_frequency = first - sample_step
    for i in range(sample_intervals + 1):
        log_frequency += sample_step
        samples.append(
            DampingFilter(
                two_pi * 10.0 ** (first + Float64(i) * sample_step),
                _urd_ordinate(curve, log_frequency),
            )
        )
    # OpenSees tries a uniform logarithmic grid, then collocation at the
    # supplied breakpoints and their subdivisions, then fits that second grid.
    for method in range(3):
        for iteration in range(1, iterations + 1):
            var centers: List[DampingFilter] = []
            if method == 0:
                var step = (last - first) / Float64(iteration)
                log_frequency = first - step
                for i in range(iteration + 1):
                    log_frequency += step
                    centers.append(
                        DampingFilter(
                            two_pi * 10.0 ** (first + Float64(i) * step),
                            _urd_ordinate(curve, log_frequency),
                        )
                    )
            else:
                for i in range(len(curve) - 1):
                    ref a = curve[i]
                    ref b = curve[i + 1]
                    var step = (b.omega - a.omega) / Float64(iteration)
                    for j in range(iteration):
                        log_frequency = a.omega + step * Float64(j)
                        centers.append(
                            DampingFilter(
                                two_pi * 10.0**log_frequency,
                                _urd_ordinate(curve, log_frequency),
                            )
                        )
                centers.append(DampingFilter(two_pi * 10.0**last, curve[len(curve) - 1].beta))
            var filters = _urd_fit(centers, centers, True) if method == 1 else _urd_fit(
                centers, samples, False
            )
            if (
                method == 1 or _urd_passband_is_valid(filters, samples, tolerance)
            ) and _urd_stopbands_are_valid(filters, centers[0], centers[len(centers) - 1]):
                if print_fit:
                    var alpha = String()
                    var omega = String()
                    var ordinates = String()
                    for i in range(len(filters)):
                        alpha += String(filters[i].beta / centers[i].beta, " ")
                        omega += String(filters[i].omega, " ")
                        ordinates += String(centers[i].beta, " ")
                    print("damping URD: nFilter", len(filters))
                    print("damping URD: alpha:")
                    print(alpha)
                    if method != 1:
                        print("damping URD: nf", len(samples))
                    print("damping URD: omega_cn:")
                    print(omega)
                    print("damping URD: ita_omega_cn:")
                    print(ordinates)
                return filters^
    raise Error("URD damping filter fit did not converge")
