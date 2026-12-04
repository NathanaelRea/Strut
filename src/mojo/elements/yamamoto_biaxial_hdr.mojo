from std.math import pi, sqrt

comptime YamamotoShear = Array[Float64, 2]


struct YamamotoBiaxialHDR(ImplicitlyCopyable, Movable):
    var area: Float64
    var height: Float64
    var rubber_scale: Float64
    var hysteretic_scale: Float64

    def __init__(
        out self,
        outer_diameter: Float64,
        inner_diameter: Float64,
        height: Float64,
        rubber_scale: Float64,
        hysteretic_scale: Float64,
    ):
        self.area = (outer_diameter * outer_diameter - inner_diameter * inner_diameter) * pi / 4.0
        self.height = height
        self.rubber_scale = rubber_scale
        self.hysteretic_scale = hysteretic_scale

    def initial_tangent(self) -> Float64:
        return (0.22 * self.rubber_scale + self.hysteretic_scale) * 1.0e6 * self.area / self.height

    def evaluate(
        self,
        displacement: YamamotoShear,
        committed_displacement: YamamotoShear,
        committed_internal: YamamotoShear,
    ) -> Tuple[YamamotoShear, YamamotoShear]:
        var delta_y = displacement[0] - committed_displacement[0]
        var delta_z = displacement[1] - committed_displacement[1]
        var delta = sqrt(delta_y * delta_y + delta_z * delta_z)
        var alpha = 0.25 * self.height
        var epsilon = 2.220446049250313e-16
        var internal = committed_internal.copy()
        if delta >= epsilon:
            var committed_norm = sqrt(internal[0] * internal[0] + internal[1] * internal[1])
            if committed_norm < epsilon:
                internal[0] += delta_y / alpha
                internal[1] += delta_z / alpha
            else:
                var decay = committed_norm**0.7 / committed_norm
                internal[0] += delta / alpha * (delta_y / delta - decay * internal[0])
                internal[1] += delta / alpha * (delta_z / delta - decay * internal[1])

        var shear_y = displacement[0] / self.height
        var shear_z = displacement[1] / self.height
        var gamma = sqrt(shear_y * shear_y + shear_z * shear_z)
        var rubber_stress = 0.22 * gamma
        if gamma >= 1.8:
            var excess = gamma - 1.8
            rubber_stress += 0.20 * excess * excess
        var rubber = self.rubber_scale * rubber_stress * self.area * 1.0e6
        var force = YamamotoShear(fill=0.0)
        if rubber >= epsilon:
            force[0] = rubber * shear_y / gamma
            force[1] = rubber * shear_z / gamma
        if sqrt(internal[0] * internal[0] + internal[1] * internal[1]) >= epsilon:
            var stress = 0.25 + 0.02 * gamma + 0.016 * gamma * gamma * gamma
            var hysteretic = self.hysteretic_scale * stress * self.area * 1.0e6
            force[0] += hysteretic * internal[0]
            force[1] += hysteretic * internal[1]
        return (internal^, force^)
