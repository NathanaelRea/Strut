from std.math import sqrt


@fieldwise_init
struct EQPath(ImplicitlyCopyable, Movable):
    var length: Float64
    var method: Int

    def __init__(out self):
        self = EQPath(0.0, 1)

    def predict(self, direction: List[Float64], previous_step: List[Float64]) -> Float64:
        var projection = 0.0
        var norm_squared = 0.0
        for i in range(len(direction)):
            projection += previous_step[i] * direction[i]
            norm_squared += direction[i] * direction[i]
        var increment = self.length / sqrt(norm_squared)
        return -increment if projection < 0.0 else increment

    def correct(
        self,
        direction: List[Float64],
        residual: List[Float64],
        step_displacement: List[Float64],
        initial_displacement: List[Float64],
        previous_direction: List[Float64],
    ) -> Optional[Float64]:
        var method = self.method
        if method == 9:
            # The OpenSees local minimum branch leaves the load unchanged.
            return 0.0
        if method == 4 or method == 7:
            return self._quadratic(direction, residual, step_displacement)
        if method == 2:
            return self._normal_correction(direction, residual, initial_displacement)
        if method == 3:
            return self._normal_correction(direction, residual, step_displacement)
        if method == 6 and len(previous_direction) == len(direction):
            return self._normal_correction(direction, residual, previous_direction)
        var step_projection = 0.0
        if method == 8:
            for i in range(len(direction)):
                step_projection += step_displacement[i] * direction[i]
        return self._normal_correction(direction, residual, direction, step_projection)

    def _normal_correction(
        self,
        direction: List[Float64],
        residual: List[Float64],
        plane_normal: List[Float64],
        step_projection: Float64 = 0.0,
    ) -> Optional[Float64]:
        var numerator = 0.0
        var denominator = 0.0
        for i in range(len(direction)):
            numerator += plane_normal[i] * residual[i]
            denominator += plane_normal[i] * direction[i]
        if denominator == 0.0:
            return None
        return -(step_projection + numerator) / denominator

    def _quadratic(
        self,
        direction: List[Float64],
        residual: List[Float64],
        step_displacement: List[Float64],
    ) -> Optional[Float64]:
        var a = 0.0
        var step_dot_direction = 0.0
        var step_dot_residual = 0.0
        var step_norm_squared = 0.0
        var residual_dot_direction = 0.0
        var residual_norm_squared = 0.0
        var combined_dot_direction = 0.0
        var combined_dot_step = 0.0
        var combined_dot_residual = 0.0
        for i in range(len(direction)):
            var q = direction[i]
            var r = residual[i]
            var step = step_displacement[i]
            var combined = step + r
            a += q * q
            step_dot_direction += step * q
            step_dot_residual += step * r
            step_norm_squared += step * step
            residual_dot_direction += r * q
            residual_norm_squared += r * r
            combined_dot_direction += combined * q
            combined_dot_step += combined * step
            combined_dot_residual += combined * r
        if a == 0.0:
            return None
        var b: Float64
        var c: Float64
        if self.method == 4:
            b = 2.0 * combined_dot_direction
            c = combined_dot_step + combined_dot_residual - self.length * self.length
        else:
            b = step_dot_direction + 2.0 * residual_dot_direction
            c = step_dot_residual + residual_norm_squared
        var discriminant = b * b - 4.0 * a * c
        if discriminant < 0.0:
            if self.method == 4:
                return None
            var minimum_residual_increment = -residual_dot_direction / a
            var corrected_norm_squared = 0.0
            var combined_norm_squared = 0.0
            for i in range(len(direction)):
                var corrected = residual[i] + minimum_residual_increment * direction[i]
                var combined = step_displacement[i] + corrected
                corrected_norm_squared += corrected * corrected
                combined_norm_squared += combined * combined
            var l1 = sqrt(combined_norm_squared)
            var l2 = sqrt(corrected_norm_squared)
            var alpha = (c - b * b / 4.0 / a) / l1 / l2
            alpha += 0.1 * (1.0 - alpha)
            discriminant = b * b - 4.0 * a * (c - alpha * l1 * l2)
        if discriminant < 0.0:
            return None
        var root = sqrt(discriminant)
        var first = (-b + root) / 2.0 / a
        var second = (-b - root) / 2.0 / a
        var projection_base = step_dot_residual + step_norm_squared
        var first_projection = projection_base + first * step_dot_direction
        var second_projection = projection_base + second * step_dot_direction
        return second if second_projection > first_projection else first

    def correct_normal_flow(
        self,
        mut displacement: List[Float64],
        direction: List[Float64],
        predictor_direction: List[Float64],
    ):
        if self.method != 5:
            return
        var numerator = 0.0
        var denominator = 0.0
        for i in range(len(direction)):
            numerator += displacement[i] * direction[i]
            denominator += predictor_direction[i] * predictor_direction[i]
        var factor = -numerator / denominator
        for i in range(len(direction)):
            displacement[i] += factor * direction[i]
