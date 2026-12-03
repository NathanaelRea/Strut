from std.math import abs, exp, sqrt
from dense_linalg import invert_section_matrix
from materials.j2_plasticity import J2Tangent, J2Vector


@fieldwise_init
struct CapPlasticityDefinition(ImplicitlyCopyable, Movable):
    var dimensions: Int
    var shear: Float64
    var bulk: Float64
    var initial_cap: Float64
    var compaction_rate: Float64
    var compaction_limit: Float64
    var aspect: Float64
    var envelope_offset: Float64
    var envelope_slope: Float64
    var envelope_exponent: Float64
    var envelope_intercept: Float64
    var tension: Float64
    var tolerance: Float64

    def strength(self, trace: Float64) -> Float64:
        return (
            self.envelope_intercept
            - self.envelope_offset * exp(-self.envelope_exponent * trace)
            + self.envelope_slope * trace
        )

    def slope(self, trace: Float64) -> Float64:
        return (
            self.envelope_offset * self.envelope_exponent * exp(-self.envelope_exponent * trace)
            + self.envelope_slope
        )

    def curvature(self, trace: Float64) -> Float64:
        return (
            self.envelope_offset
            * self.envelope_exponent
            * self.envelope_exponent
            * exp(-self.envelope_exponent * trace)
        )

    def cap_bound(self, k: Float64) -> Float64:
        return k + self.aspect * self.strength(k)

    def cap_surface(self, norm: Float64, trace: Float64, k: Float64) -> Float64:
        var distance = (trace - max(0.0, k)) / self.aspect
        return sqrt(norm * norm + distance * distance)

    def hardening(self, k: Float64, committed: Float64) -> Float64:
        return self.compaction_limit * (
            exp(-self.compaction_rate * self.cap_bound(committed))
            - exp(-self.compaction_rate * self.cap_bound(k))
        )

    def hardening_slope(self, k: Float64) -> Float64:
        return (
            self.compaction_limit
            * self.compaction_rate
            * (1.0 + self.aspect * self.slope(k))
            * exp(-self.compaction_rate * self.cap_bound(k))
        )

    def initial_hardening(self) -> Float64:
        var k = 0.0
        for _ in range(200):
            var residual = self.cap_bound(k) - self.initial_cap
            if abs(residual) <= self.tolerance:
                break
            k -= residual / (1.0 + self.aspect * self.slope(k))
        return k

    def _hardening_from_increment(self, increment: Float64, committed: Float64) -> Float64:
        var k = committed
        for _ in range(200):
            var residual = increment - self.hardening(k, committed)
            if abs(residual) <= self.tolerance:
                break
            k += residual / self.hardening_slope(k)
        return committed if k < 0.0 else k

    def mode(self, norm: Float64, trace: Float64, k: Float64) -> Int:
        var tensile_strength = self.strength(self.tension)
        var cap_strength = self.strength(k)
        var scale = 2.0 * self.shear / (9.0 * self.bulk)
        var tensile_corner = tensile_strength + scale * (self.tension - trace) / self.slope(
            self.tension
        )
        var cap_corner = cap_strength + scale * (k - trace) / self.slope(k)
        if trace <= self.tension and norm <= tensile_strength:
            return 1
        if trace <= self.tension and norm >= tensile_strength and norm <= tensile_corner:
            return 2
        if trace >= k and cap_strength <= self.cap_surface(norm, trace, k):
            return 3
        if trace <= k and norm >= cap_corner:
            return 4
        if (norm <= self.strength(trace) and self.tension <= trace < k) or (
            trace >= k and cap_strength >= self.cap_surface(norm, trace, k)
        ):
            return 6
        if tensile_corner <= norm <= cap_corner:
            return 5
        return -1

    def _envelope_trace(self, norm: Float64, trial: Float64) -> Float64:
        var trace = trial
        for _ in range(200):
            var flow = (norm - self.strength(trace)) / (2.0 * self.shear)
            var derivative = self.slope(trace)
            var residual = 9.0 * self.bulk * derivative * flow + trial - trace
            if abs(residual) < self.tolerance:
                break
            trace -= residual / (
                -9.0
                * self.bulk
                * (self.curvature(trace) * flow + derivative * derivative / (2.0 * self.shear))
                - 1.0
            )
        return trace

    def _cap_flow(self, norm: Float64, trace: Float64, k: Float64, committed: Float64) -> Float64:
        if trace == k:
            return (norm - self.strength(committed)) / (2.0 * self.shear)
        return (
            self.aspect
            * self.aspect
            * self.hardening(k, committed)
            * self.strength(k)
            / (3.0 * (trace - k))
        )

    def _cap_residual(self, norm: Float64, trial: Float64, k: Float64, flow: Float64) -> Float64:
        var strength = self.strength(k)
        var normal = norm / (1.0 + 2.0 * self.shear * flow / strength)
        var axial = (trial - k) / (self.aspect + 9.0 * self.bulk * flow / (self.aspect * strength))
        return sqrt(normal * normal + axial * axial) - strength

    def _bisect_cap(self, norm: Float64, trial: Float64, committed: Float64) -> Float64:
        var high = committed
        for _ in range(200):
            var residual = trial - 3.0 * self.bulk * self.hardening(high, committed) - high
            if abs(residual) <= self.tolerance:
                break
            high += residual / (1.0 + 3.0 * self.bulk * self.hardening_slope(high))
        var low = committed
        var lower_flow = self._cap_flow(norm, trial, low, committed)
        var lower_residual = self._cap_residual(norm, trial, low, lower_flow)
        var upper_trace = trial - 3.0 * self.bulk * self.hardening(high, committed)
        var upper_flow = (norm - self.strength(committed)) / (
            2.0 * self.shear
        ) if low == upper_trace else (
            self.aspect
            * self.aspect
            * self.hardening(high, committed)
            * self.strength(high)
            / (3.0 * (upper_trace - high))
        )
        # The pinned fallback uses the lower bound in the upper residual's denominators.
        var upper_residual = (
            self._cap_residual(norm, trial, low, upper_flow)
            + self.strength(low)
            - self.strength(high)
        )
        if lower_residual * upper_residual > 0.0:
            var increment = (high - low) * 0.05
            while low < high:
                high -= increment
        var middle = (low + high) / 2.0
        for _ in range(500):
            var trace = trial - 3.0 * self.bulk * self.hardening(middle, committed)
            var flow = self._cap_flow(norm, trace, middle, committed)
            var residual = self._cap_residual(norm, trial, middle, flow)
            if abs(residual) <= self.tolerance:
                break
            if residual * lower_residual < 0.0:
                high = middle
            else:
                low = middle
                lower_residual = residual
            middle = (low + high) / 2.0
        return committed if middle < 0.0 else middle

    def _cap_hardening(self, norm: Float64, trial: Float64, committed: Float64) -> Float64:
        var k = committed
        var tolerance = min(1.0e-7, max(self.tolerance, self.tolerance * abs(trial)))
        for iteration in range(201):
            var hardening = self.hardening(k, committed)
            var trace = trial - 3.0 * self.bulk * hardening
            if k > trace + tolerance:
                return self._bisect_cap(norm, trial, committed)
            var distance = trace - k
            var strength = self.strength(k)
            var slope = self.slope(k)
            var flow = (norm - self.strength(committed)) / (2.0 * self.shear) if abs(
                distance
            ) < tolerance else self._cap_flow(norm, trace, k, committed)
            var residual = self._cap_residual(norm, trial, k, flow)
            if abs(residual) <= self.tolerance or iteration == 200:
                break
            var hardening_slope = self.hardening_slope(k)
            var trace_slope = -3.0 * self.bulk * hardening_slope
            var flow_slope = 0.0
            if abs(distance) >= tolerance:
                flow_slope = (
                    self.aspect
                    * self.aspect
                    * (
                        (hardening_slope * strength + slope * hardening) * distance
                        - (trace_slope - 1.0) * hardening * strength
                    )
                    / (3.0 * distance * distance)
                )
            var shear_scale = 1.0 + 2.0 * self.shear * flow / strength
            var cap_scale = self.aspect + 9.0 * self.bulk * flow / (self.aspect * strength)
            var scaled_flow_slope = (flow_slope * strength - flow * slope) / (strength * strength)
            var shear_stress = norm / shear_scale
            var cap_stress = (trial - k) / cap_scale
            var shear_slope = -shear_stress * 2.0 * self.shear * scaled_flow_slope / shear_scale
            var cap_slope = (
                -1.0 - cap_stress * 9.0 * self.bulk * scaled_flow_slope / self.aspect
            ) / cap_scale
            var derivative = (shear_stress * shear_slope + cap_stress * cap_slope) / sqrt(
                shear_stress * shear_stress + cap_stress * cap_stress
            ) - slope
            k -= residual / derivative
        return k


def default_cap_plasticity(
    dimensions: Int, shear: Float64, bulk: Float64
) -> CapPlasticityDefinition:
    return CapPlasticityDefinition(
        dimensions,
        shear,
        bulk,
        1.1032e8,
        4.6412e-10,
        0.42,
        4.43,
        7.9979e6,
        0.11,
        6.3816e-8,
        2.6614e7,
        -2.0684e6,
        1.0e-10,
    )


def _trace(v: J2Vector) -> Float64:
    return v[0] + v[1] + v[2]


def _deviator(v: J2Vector, trace: Float64) -> J2Vector:
    var dev = v.copy()
    for i in range(3):
        dev[i] -= trace / 3.0
    return dev^


def _identity(i: Int) -> Float64:
    return 1.0 if i < 3 else 0.0


def _weight(i: Int) -> Float64:
    return 1.0 if i < 3 else 2.0


def _dot(a: J2Vector, b: J2Vector) -> Float64:
    var result = 0.0
    for i in range(6):
        result += _weight(i) * a[i] * b[i]
    return result


def _product(matrix: J2Tangent, vector: J2Vector) -> J2Vector:
    var product = J2Vector(fill=0.0)
    for i in range(6):
        for j in range(6):
            product[i] += matrix[6 * i + j] * vector[j]
    return product^


@fieldwise_init
struct _CapSurface(Movable):
    var normal: J2Vector
    var curvature: J2Tangent


def _surface(mat: CapPlasticityDefinition, stress: J2Vector, k: Float64, mode: Int) -> _CapSurface:
    var gradient = J2Vector(fill=0.0)
    var curvature = J2Tangent(fill=0.0)
    if mode == 1:
        for i in range(3):
            gradient[i] = -1.0
        return _CapSurface(gradient^, curvature^)
    var trace = _trace(stress)
    var dev = _deviator(stress, trace)
    var norm = sqrt(_dot(dev, dev))
    var scale = mat.cap_surface(norm, trace, k) if mode == 3 else norm
    var shift = (
        trace - max(0.0, k)
    ) / scale / mat.aspect / mat.aspect if mode == 3 else -mat.slope(trace)
    var hydrostatic = 1.0 / mat.strength(
        k
    ) / mat.aspect / mat.aspect if mode == 3 else mat.curvature(trace)
    var denominator = mat.strength(k) if mode == 3 else norm
    for i in range(6):
        gradient[i] = dev[i] / scale + shift * _identity(i)
    for i in range(6):
        for j in range(6):
            var vi = gradient[i] if mode == 3 else dev[i] / norm
            var vj = gradient[j] if mode == 3 else dev[j] / norm
            var deviatoric = (1.0 if i == j else 0.0) - _identity(i) * _identity(j) / 3.0
            curvature[6 * i + j] = deviatoric / denominator + _weight(j) * (
                -vi * vj / denominator + hydrostatic * _identity(i) * _identity(j)
            )
    return _CapSurface(gradient^, curvature^)


def _consistent_tangent(
    mat: CapPlasticityDefinition,
    stress: J2Vector,
    k: Float64,
    mode: Int,
    envelope_flow: Float64,
    cap_flow: Float64,
    tensile_flow: Float64,
) -> J2Tangent:
    var result = J2Tangent(fill=0.0)
    if mode == 6 or (envelope_flow == 0.0 and cap_flow == 0.0 and tensile_flow == 0.0):
        for i in range(6):
            for j in range(6):
                result[6 * i + j] = (mat.bulk - 2.0 / 3.0 * mat.shear) * _identity(i) * _identity(j)
            result[7 * i] += 2.0 * mat.shear / _weight(i)
        return result^

    var primary_mode = mode if mode == 1 or mode == 3 else 5
    var primary_flow = envelope_flow if primary_mode == 5 else cap_flow
    var primary = _surface(mat, stress, k, primary_mode)
    var secondary_mode = 3 if mode == 4 else 1
    var secondary = _surface(mat, stress, k, secondary_mode)
    var compliance = J2Tangent(fill=0.0)
    var shear_compliance = 1.0 / (2.0 * mat.shear)
    var volumetric_compliance = 1.0 / (9.0 * mat.bulk) - shear_compliance / 3.0
    for i in range(6):
        for j in range(6):
            var index = 6 * i + j
            compliance[index] = volumetric_compliance * _identity(i) * _identity(j)
            compliance[index] += primary_flow * primary.curvature[index]
            if mode == 4:
                compliance[index] += cap_flow * secondary.curvature[index]
        compliance[7 * i] += shear_compliance
    _ = invert_section_matrix(compliance, 6, result)
    var first = _product(result, primary.normal)
    var a = _dot(primary.normal, first)
    if mode == 1 or mode == 5:
        for i in range(6):
            for j in range(6):
                var index = 6 * i + j
                result[index] = result[index] / _weight(j) - first[i] * first[j] / a
        return result^

    var b = 0.0
    var c = 0.0
    var d = 0.0
    if mode == 3:
        var trace = _trace(stress)
        var dev = _deviator(stress, trace)
        var norm_squared = _dot(dev, dev)
        var surface = mat.cap_surface(sqrt(norm_squared), trace, k)
        var radius_squared = mat.aspect * mat.aspect
        var distance = trace - max(0.0, k)
        var strength = mat.strength(k)
        var denominator = radius_squared * strength * strength * strength
        for i in range(6):
            secondary.normal[i] = (dev[i] * (trace - k) - _identity(i) * norm_squared) / denominator
        var axial_gradient = distance / surface / radius_squared
        var mixed_axial_gradient = (
            (distance * distance - radius_squared * surface * surface)
            / (radius_squared * radius_squared * surface * surface * surface)
        ) if k >= 0.0 else 0.0
        b = (axial_gradient + mat.slope(k)) / cap_flow
        c = axial_gradient / cap_flow
        d = mixed_axial_gradient / cap_flow - mat.hardening_slope(k) / (3.0 * cap_flow * cap_flow)
    var second = _product(result, secondary.normal)
    b += _dot(primary.normal, second)
    c += _dot(secondary.normal, first)
    d += _dot(secondary.normal, second)
    var determinant = a * d - b * c
    for i in range(6):
        for j in range(6):
            var index = 6 * i + j
            result[index] = (
                result[index] / _weight(j)
                - (
                    d * first[i] * first[j]
                    - b * first[i] * second[j]
                    - c * second[i] * first[j]
                    + a * second[i] * second[j]
                )
                / determinant
            )
    return result^


struct CapPlasticityPoint(ImplicitlyCopyable, Movable):
    var committed: J2Vector
    var plastic: J2Vector
    var committed_k: Float64
    var k: Float64
    var strain: J2Vector
    var stress: J2Vector
    var tangent: J2Tangent

    def __init__(out self, mat: CapPlasticityDefinition):
        self.committed = J2Vector(fill=0.0)
        self.plastic = J2Vector(fill=0.0)
        self.committed_k = mat.initial_hardening()
        self.k = self.committed_k
        self.strain = J2Vector(fill=0.0)
        self.stress = J2Vector(fill=0.0)
        self.tangent = J2Tangent(fill=0.0)

    def __init__(out self, *, copy: Self):
        self.committed = copy.committed.copy()
        self.plastic = copy.plastic.copy()
        self.committed_k = copy.committed_k
        self.k = copy.k
        self.strain = copy.strain.copy()
        self.stress = copy.stress.copy()
        self.tangent = copy.tangent.copy()

    def commit(mut self):
        self.committed = self.plastic.copy()
        self.committed_k = self.k

    def evaluate(mut self, mat: CapPlasticityDefinition, engineering: J2Vector):
        for i in range(6):
            self.strain[i] = -engineering[i] / _weight(i)
        var strain_trace = _trace(self.strain)
        var plastic_trace = _trace(self.committed)
        var strain_dev = _deviator(self.strain, strain_trace)
        var plastic_dev = _deviator(self.committed, plastic_trace)
        var trial_dev = J2Vector(fill=0.0)
        for i in range(6):
            trial_dev[i] = 2.0 * mat.shear * (strain_dev[i] - plastic_dev[i])
        var trial_trace = 3.0 * mat.bulk * (strain_trace - plastic_trace)
        var trial_norm = sqrt(_dot(trial_dev, trial_dev))
        var mode = mat.mode(trial_norm, trial_trace, self.committed_k)
        var stress_trace = trial_trace
        var stress_norm = trial_norm
        var dev_flow = 0.0
        var vol_flow = 0.0
        var envelope_flow = 0.0
        var cap_flow = 0.0
        var tensile_flow = 0.0
        self.k = self.committed_k
        if mode == 1 or mode == 2:
            stress_trace = mat.tension
            tensile_flow = (mat.tension - trial_trace) / (9.0 * mat.bulk)
            if mode == 2:
                stress_norm = mat.strength(mat.tension)
                envelope_flow = (trial_norm - stress_norm) / (2.0 * mat.shear)
                tensile_flow -= envelope_flow * mat.slope(mat.tension)
                dev_flow = envelope_flow / trial_norm
            vol_flow = -3.0 * (envelope_flow * mat.slope(mat.tension) + tensile_flow)
            self.k = mat._hardening_from_increment(vol_flow, self.committed_k)
        elif mode == 3:
            var tolerance = min(1.0e-7, mat.tolerance * self.committed_k)
            self.k = trial_trace if abs(trial_trace - self.committed_k) < tolerance else (
                mat._cap_hardening(trial_norm, trial_trace, self.committed_k)
            )
            var hardening = mat.hardening(self.k, self.committed_k)
            var strength = mat.strength(self.k)
            var aspect_squared = mat.aspect * mat.aspect
            stress_trace = trial_trace - 3.0 * mat.bulk * hardening
            cap_flow = aspect_squared * hardening * strength / (3.0 * (stress_trace - self.k))
            stress_norm = trial_norm / (1.0 + 2.0 * mat.shear * cap_flow / strength)
            stress_trace = self.k + (trial_trace - self.k) / (
                1.0 + 9.0 * mat.bulk * cap_flow / (aspect_squared * strength)
            )
            var surface = mat.cap_surface(stress_norm, stress_trace, self.k)
            dev_flow = (stress_norm / trial_norm) * cap_flow / surface
            vol_flow = 3.0 * cap_flow * (stress_trace - self.k) / (aspect_squared * surface)
        elif mode == 4:
            stress_trace = self.k
            stress_norm = mat.strength(self.k)
            envelope_flow = (self.k - trial_trace) / (9.0 * mat.bulk * mat.slope(self.k))
            cap_flow = (trial_norm - stress_norm) / (2.0 * mat.shear) - envelope_flow
            dev_flow = (stress_norm / trial_norm) * (envelope_flow + cap_flow) / stress_norm
            vol_flow = -3.0 * envelope_flow * mat.slope(self.k)
        elif mode == 5:
            stress_trace = mat._envelope_trace(trial_norm, trial_trace)
            envelope_flow = (trial_norm - mat.strength(stress_trace)) / (2.0 * mat.shear)
            stress_norm = trial_norm - 2.0 * mat.shear * envelope_flow
            dev_flow = (stress_norm / trial_norm) * envelope_flow / stress_norm
            vol_flow = -3.0 * envelope_flow * mat.slope(stress_trace)
            self.k = mat._hardening_from_increment(vol_flow, self.committed_k)
        var scale = stress_norm / trial_norm if 2 <= mode <= 5 else 1.0
        for i in range(6):
            self.plastic[i] = (
                plastic_dev[i]
                + dev_flow * trial_dev[i]
                + ((plastic_trace + vol_flow) / 3.0) * _identity(i)
            )
            self.stress[i] = scale * trial_dev[i] + stress_trace / 3.0 * _identity(i)
        self.tangent = _consistent_tangent(
            mat, self.stress, self.k, mode, envelope_flow, cap_flow, tensile_flow
        )
