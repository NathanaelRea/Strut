from std.math import abs, pow, sqrt


struct ConcreteZ01Definition(ImplicitlyCopyable):
    var strength: Float64
    var peak_strain: Float64
    var l01: Bool

    def __init__(out self, strength: Float64, peak_strain: Float64, l01: Bool = False):
        self.strength = strength
        self.peak_strain = peak_strain
        self.l01 = l01

    def initial_tangent(self) -> Float64:
        return (1.7 if self.l01 else 2.0) * self.strength / self.peak_strain

    def compressive_modulus(self) -> Float64:
        return (1.4 if self.l01 else 2.0) * self.strength / self.peak_strain

    def cracking_stress(self) -> Float64:
        return 0.31 * sqrt(-self.strength)


@fieldwise_init
struct ConcreteWallVariables(ImplicitlyCopyable):
    var exponent: Float64
    var softening: Float64
    var damage: Float64
    var strain_scale: Float64
    var transverse_strain: Float64


comptime _CRACK_STRAIN = 0.00008
comptime _Point = SIMD[DType.float64, 2]


struct ConcreteZ01State(ImplicitlyCopyable):
    var strain: Float64
    var stress: Float64
    var tangent: Float64
    var loading: Int
    var committed: SIMD[DType.float64, 4]
    var committed_loading: Int
    var reload_path: Int
    var compression_reversal: _Point
    var ascending_reversal: _Point
    var tension_reversal: _Point
    var zero_crossing: Float64
    var softening: Float64
    var wall: ConcreteWallVariables

    def __init__(out self, mat: ConcreteZ01Definition):
        self.strain = 0.0
        self.stress = 0.0
        self.tangent = mat.compressive_modulus()
        self.loading = 0
        self.committed = SIMD[DType.float64, 4](0.0, 0.0, self.tangent, 0.0)
        self.committed_loading = 0
        self.reload_path = 0
        self.compression_reversal = _Point(0.0)
        self.ascending_reversal = _Point(0.0)
        self.tension_reversal = _Point(0.0)
        self.zero_crossing = 0.0
        self.softening = 1.0
        self.wall = ConcreteWallVariables(2.0, 1.0, 1.0, 1.0, 0.0)

    def commit(mut self):
        self.committed = SIMD[DType.float64, 4](self.strain, self.stress, self.tangent, 0.0)
        self.committed_loading = self.loading

    def revert(mut self):
        self.strain = self.committed[0]
        self.stress = self.committed[1]
        self.tangent = self.committed[2]
        self.loading = self.committed_loading

    def _wall_variables(self, mat: ConcreteZ01Definition) -> _Point:
        if mat.l01:
            var beta = abs(self.wall.strain_scale)
            return _Point((1.0 - beta / 24.0) * (1.15 + beta * (0.09 * beta - 1.0) / 6.0), 1.0)
        return _Point(1.0, self.wall.strain_scale)

    def evaluate(mut self, mat: ConcreteZ01Definition, strain: Float64):
        self.strain = strain
        self.loading = self.committed_loading
        self.softening = 1.0
        if self.wall.transverse_strain > 0.0:
            var wall = self._wall_variables(mat)
            self.softening = (
                self.wall.softening
                * 5.8
                * wall[0]
                / sqrt(-mat.strength * (1.0 + 400.0 * self.wall.transverse_strain / wall[1]))
            )
            # The ordered comparisons preserve an undefined softening from a negative radicand.
            if self.softening >= 0.9:
                self.softening = 0.9
            if self.softening <= 0.25:
                self.softening = 0.25
        var increment = strain - self.committed[0]
        if self.loading == 0:
            self._envelope(mat)
        if self.loading == 1 or self.loading == 2:
            if increment < 0.0:
                self._envelope(mat)
                return
            self.reload_path = self.loading
            self.compression_reversal = _Point(self.committed[0], self.committed[1])
            if self.loading == 1:
                self.ascending_reversal = self.compression_reversal
            var slope = self._compression_reload_slope(mat)
            self.zero_crossing = self.compression_reversal[0] - self.compression_reversal[1] / slope
            self.loading = 5
            self._path_five(slope)
            if self.stress > 0.0:
                self.loading = 7
                self._path_seven(mat)
        elif self.loading == 3:
            self._envelope(mat)
        elif self.loading == 4:
            if increment > 0.0:
                self._envelope(mat)
                return
            self.tension_reversal = _Point(self.committed[0], self.committed[1])
            self.loading = 6
            self._path_six(mat)
        elif self.loading == 5:
            var slope = self._compression_reload_slope(mat)
            self._path_five(slope)
            if increment < 0.0 and self.strain < self._compression_intersection(mat, slope, False):
                self._envelope(mat)
            elif increment >= 0.0 and self.stress > 0.0:
                self.loading = 7
                self._path_seven(mat)
        elif self.loading == 6:
            self._path_six(mat)
        elif self.loading == 7:
            self._path_seven(mat)
            if increment < 0.0 and self.strain < self.zero_crossing:
                self.loading = 5
                var slope = self._compression_reload_slope(mat)
                self._path_five(slope)
                if self.strain < self._compression_intersection(mat, slope, False):
                    self._envelope(mat)

    def _compression_reload_slope(self, mat: ConcreteZ01Definition) -> Float64:
        return mat.compressive_modulus() * (1.0 if self.reload_path == 1 else 0.8)

    def _path_five(mut self, slope: Float64):
        self.tangent = slope
        self.stress = (
            slope * (self.strain - self.compression_reversal[0]) + self.compression_reversal[1]
        )

    def _path_seven(mut self, mat: ConcreteZ01Definition):
        var end = max(_CRACK_STRAIN, self.tension_reversal[0])
        if self.strain > end:
            self._envelope(mat)
        else:
            var stress = self.tension_reversal[1] if self.tension_reversal[0] > _CRACK_STRAIN else (
                mat.cracking_stress()
            )
            self.tangent = stress / (end - self.zero_crossing)
            self.stress = self.tangent * (self.strain - self.zero_crossing)

    def _path_six(mut self, mat: ConcreteZ01Definition):
        var crack = mat.cracking_stress()
        var a = self.tension_reversal[0]
        var sa = self.tension_reversal[1]
        var b = a / 3.0
        var sc = -1.5 * crack + 0.8 * sa
        var root = 1.0 - sc / self.softening / mat.strength
        var c = 0.0 if root < 0.0 else self.softening * mat.peak_strain * (1.0 - sqrt(root))
        if self.strain > a:
            self._envelope(mat)
        elif self.strain > b:
            self.tangent = (sa + 0.2 * crack) / (a - b)
            self.stress = sa + self.tangent * (self.strain - a)
        elif self.strain > c:
            self.tangent = (sc + 0.2 * crack) / (c - b)
            self.stress = self.tangent * (self.strain - b) - 0.2 * crack
        elif self.reload_path == 0:
            self._envelope(mat)
        else:
            var coefficient = 1.0 if self.reload_path == 1 else 0.93
            self.tangent = (
                coefficient
                * (self.compression_reversal[1] - sc)
                / (self.compression_reversal[0] - c)
            )
            self.stress = self.tangent * (self.strain - c) + sc
            var slope = coefficient * self.compression_reversal[1] / self.compression_reversal[0]
            if self.strain < self._compression_intersection(mat, slope, True):
                self._envelope(mat)

    def _envelope(mut self, mat: ConcreteZ01Definition):
        if self.strain >= 0.0:
            var crack = mat.cracking_stress()
            if self.strain <= _CRACK_STRAIN:
                self.loading = 3
                self.tangent = crack / _CRACK_STRAIN
                self.stress = self.tangent * self.strain
            else:
                self.loading = 4
                self.stress = crack * pow(_CRACK_STRAIN / self.strain, 0.4)
                self.tangent = -crack * 0.4 * pow(_CRACK_STRAIN, 0.4) * pow(self.strain, -1.4)
            return
        var ratio = self.strain / (self.softening * mat.peak_strain)
        var peak = self.wall.damage * self.softening * mat.strength
        if ratio <= 1.0:
            self.loading = 1
            self.stress = peak * (2.0 * ratio - ratio * ratio)
            self.tangent = self.wall.damage * 2.0 * mat.strength / mat.peak_strain * (1.0 - ratio)
            if mat.l01 and self.stress >= 0.84 * peak:
                self.tangent = mat.compressive_modulus()
                self.stress = self.tangent * self.strain
        else:
            self.loading = 2
            var slope_scale = 4.0 / self.softening - 1.0
            var relative = (ratio - 1.0) / slope_scale
            self.stress = peak * (1.0 - pow(relative, self.wall.exponent))
            self.tangent = (
                -self.wall.damage
                * mat.strength
                * self.wall.exponent
                * pow(relative, self.wall.exponent - 1.0)
                / mat.peak_strain
                / slope_scale
            )
            if self.stress > 0.2 * peak:
                self.stress = 0.2 * peak
                self.tangent = 0.0

    def _compression_intersection(
        self, mat: ConcreteZ01Definition, slope: Float64, from_tension: Bool
    ) -> Float64:
        var peak_strain = self.softening * mat.peak_strain
        var peak_stress = self.softening * self.wall.damage * mat.strength
        if mat.l01 and self.ascending_reversal[1] > peak_stress:
            return self.ascending_reversal[0]
        var elastic = mat.compressive_modulus() * self.wall.damage
        var scale = peak_strain * mat.peak_strain / (self.wall.damage * mat.strength)
        var intercept = 0.0 if from_tension else (
            self.compression_reversal[1] - slope * self.compression_reversal[0]
        )
        var linear = (slope - elastic) * scale
        var constant = intercept * scale
        var ascending = -linear if from_tension else (
            -0.5 * linear - 0.5 * sqrt(linear * linear - 4.0 * constant)
        )
        if ascending > peak_strain:
            return ascending
        var strain = 1.5 * peak_strain
        var width = pow(4.0 / self.softening - 1.0, self.wall.exponent)
        var count = 50 if slope * peak_strain + intercept < peak_stress else 0
        while count < 50:
            var strain_ratio = strain / peak_strain - 1.0
            var residual = (
                peak_stress
                - peak_stress * pow(strain_ratio, self.wall.exponent) / width
                - slope * strain
                - intercept
            )
            if not (abs(residual) > 1.0e-4):
                break
            var derivative = (
                -self.wall.exponent
                * self.wall.damage
                * mat.strength
                * pow(strain_ratio, self.wall.exponent - 1.0)
                / width
                / mat.peak_strain
                - slope
            )
            strain -= residual / derivative
            count += 1
        var line_stress = 0.0 if count == 50 else slope * strain + intercept
        if line_stress > self.wall.damage * 0.2 * self.softening * mat.strength:
            return (self.wall.damage * 0.2 * self.softening * mat.strength - intercept) / slope
        return 0.0 if count == 50 else strain

    def transverse_tangent(self, mat: ConcreteZ01Definition) -> Float64:
        if (
            self.wall.transverse_strain <= 0.0
            or self.softening == 0.25
            or self.softening == 0.9
            or self.loading not in [1, 2]
        ):
            return 0.0
        var ratio = self.strain / (self.softening * mat.peak_strain)
        var wall = self._wall_variables(mat)
        var scale = (
            -self.wall.damage
            * wall[0]
            * 1160.0
            * sqrt(-mat.strength)
            / wall[1]
            * pow(1.0 + 400.0 * self.wall.transverse_strain / wall[1], -1.5)
        )
        if self.loading == 1:
            return scale * ratio * ratio
        if self.tangent == 0.0:
            return 0.0
        var width = 4.0 / self.softening
        return scale * (
            1.0
            - (ratio - 1.0)
            / pow(width - 1.0, 3.0)
            * (1.0 - 12.0 / self.softening + (width + 1.0) * ratio)
        )
