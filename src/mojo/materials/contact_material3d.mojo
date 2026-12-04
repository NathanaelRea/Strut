from std.math import sqrt

comptime ContactSlip = SIMD[DType.float64, 2]
comptime ContactMetric = SIMD[DType.float64, 4]


def slip_dot(a: ContactSlip, b: ContactSlip) -> Float64:
    return a[0] * b[0] + a[1] * b[1]


def metric_times(m: ContactMetric, s: ContactSlip) -> ContactSlip:
    return ContactSlip(m[0] * s[0] + m[1] * s[1], m[2] * s[0] + m[3] * s[1])


def metric_det(m: ContactMetric) -> Float64:
    return m[0] * m[3] - m[1] * m[2]


def inverse_metric(m: ContactMetric) -> ContactMetric:
    return ContactMetric(m[3], -m[1], -m[2], m[0]) / metric_det(m)


struct ContactMaterial3D(ImplicitlyCopyable, Movable):
    var mu: Float64
    var stiffness: Float64
    var cohesion: Float64
    var tensile: Float64
    var normal_force: Float64
    var shear_force: ContactSlip
    var shear_tangent: ContactMetric
    var normal_coupling: ContactSlip
    var committed_slip: ContactSlip
    var elastic_slip: ContactSlip

    def __init__(
        out self,
        mu: Float64,
        stiffness: Float64,
        cohesion: Float64,
        tensile: Float64,
    ):
        self.mu = mu
        self.stiffness = stiffness
        self.cohesion = cohesion
        self.tensile = min(tensile, cohesion / mu) if mu != 0.0 else 0.0
        self.normal_force = 0.0
        self.shear_force = ContactSlip(0.0)
        self.shear_tangent = ContactMetric(0.0)
        self.normal_coupling = ContactSlip(0.0)
        self.committed_slip = ContactSlip(0.0)
        self.elastic_slip = ContactSlip(0.0)

    def evaluate(
        mut self,
        slip: ContactSlip,
        normal_force: Float64,
        metric: ContactMetric,
        friction: Bool,
    ):
        var mu = self.mu if friction else 0.0
        var cohesion = self.cohesion if friction else 0.0
        var tension = self.tensile if friction else 0.0
        self.normal_force = normal_force
        self.elastic_slip = self.committed_slip + slip if normal_force > -tension else ContactSlip(
            0.0
        )
        var covariant = metric_times(metric, self.elastic_slip)
        var norm = sqrt(slip_dot(covariant, self.elastic_slip))
        var yield_error = self.stiffness * norm - mu * normal_force - cohesion
        self.shear_force = self.stiffness * covariant
        self.shear_tangent = self.stiffness * metric if normal_force >= -tension else ContactMetric(
            0.0
        )
        self.normal_coupling = ContactSlip(0.0)
        if yield_error > 0.0 and normal_force > -tension and norm > 1.0e-12:
            var scale = 1.0 - (yield_error / self.stiffness * 0.999999999999) / norm
            var direction = covariant / norm
            self.elastic_slip *= scale
            self.shear_force *= scale
            self.shear_tangent = (
                self.stiffness
                * scale
                * (
                    metric
                    - ContactMetric(
                        direction[0] * direction[0],
                        direction[0] * direction[1],
                        direction[1] * direction[0],
                        direction[1] * direction[1],
                    )
                )
            )
            self.normal_coupling = mu * direction

    def commit(mut self):
        self.committed_slip = self.elastic_slip
