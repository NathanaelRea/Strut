from std.math import sqrt

from materials.multi_yield import SoilTensor


@fieldwise_init
struct PressureDependMultiYield03Parameters(ImplicitlyCopyable, Movable):
    var stress_path: Int
    var contraction_cyclic: Float64
    var contraction_initial: Float64

    def surface_ratio(self, sine: Float64) -> Float64:
        if self.stress_path == 1:
            return 6.0 * sine / (3.0 + sine)
        if self.stress_path == 2:
            return sqrt(3.0) * sine
        return 6.0 * sine / (3.0 - sine)

    def contraction_factor(
        self, initial: SoilTensor, committed: SoilTensor, residual_pressure: Float64
    ) -> Float64:
        var start = initial.vector()
        var current = committed.vector()
        var height = abs(start[0] + start[1] + start[2]) / 3.0 + abs(residual_pressure)
        var start_ratio = (
            sqrt(start[3] * start[3] + start[4] * start[4] + start[5] * start[5]) / height
        )
        var current_ratio = (
            sqrt(current[3] * current[3] + current[4] * current[4] + current[5] * current[5])
            / height
        )
        var amplitude = abs(current_ratio - start_ratio) * self.contraction_cyclic
        var initial_scale = 1.0 + self.contraction_initial * start_ratio
        return (1.0 + amplitude * amplitude * amplitude) * (initial_scale * initial_scale)
