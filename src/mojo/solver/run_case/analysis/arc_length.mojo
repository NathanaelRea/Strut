# The spherical and linearized constraints in OpenSees ArcLength.cpp and
# ArcLength1.cpp. Both use the previous step's load increment to pick the
# predictor sign.
from std.math import sqrt


@fieldwise_init
struct ArcLength(ImplicitlyCopyable, Movable):
    var length_squared: Float64
    var alpha_squared: Float64
    var linearized: Bool

    def __init__(out self):
        self = ArcLength(0.0, 0.0, False)

    def predict(self, direction: List[Float64], previous_increment: Float64) -> Float64:
        var norm_squared = 0.0
        for value in direction:
            norm_squared += value * value
        var increment = sqrt(self.length_squared / (norm_squared + self.alpha_squared))
        return -increment if previous_increment < 0.0 else increment

    def correct(
        self,
        direction: List[Float64],
        residual: List[Float64],
        step_displacement: List[Float64],
        step_load: Float64,
    ) -> Optional[Float64]:
        var weighted_load = self.alpha_squared * step_load
        var step_dot_residual = 0.0
        var step_dot_direction = 0.0
        if self.linearized:
            # In the C++ expression, + binds before the overloaded dot product (^).
            # Vector::operator+(double) adds the load term to every entry.
            for i in range(len(direction)):
                step_dot_residual += step_displacement[i] * residual[i]
                step_dot_direction += step_displacement[i] * (direction[i] + weighted_load)
            if step_dot_direction == 0.0:
                return None
            return -step_dot_residual / step_dot_direction

        var direction_norm_squared = 0.0
        var direction_dot_residual = 0.0
        var residual_norm_squared = 0.0
        var step_norm_squared = 0.0
        for i in range(len(direction)):
            step_dot_residual += step_displacement[i] * residual[i]
            step_dot_direction += step_displacement[i] * direction[i]
            direction_norm_squared += direction[i] * direction[i]
            direction_dot_residual += direction[i] * residual[i]
            residual_norm_squared += residual[i] * residual[i]
            step_norm_squared += step_displacement[i] * step_displacement[i]
        var a = self.alpha_squared + direction_norm_squared
        var b = 2.0 * (weighted_load + direction_dot_residual + step_dot_direction)
        var c = 2.0 * step_dot_residual + residual_norm_squared
        var discriminant = b * b - 4.0 * a * c
        if discriminant < 0.0 or a == 0.0:
            return None
        var root = sqrt(discriminant)
        var first = (-b + root) / (2.0 * a)
        var theta = step_norm_squared + step_dot_residual + first * step_dot_direction
        return first if theta > 0.0 else (-b - root) / (2.0 * a)
