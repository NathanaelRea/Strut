from std.ffi import external_call
from std.math import exp, log


struct PyUCLAHistory(ImplicitlyCopyable):
    var offsets: SIMD[DType.float64, 2]
    var strengths: SIMD[DType.float64, 2]
    var drag_offset: Float64

    def __init__(out self):
        self.offsets = 0.0
        self.strengths = 0.0
        self.drag_offset = 0.0

    def evaluate(
        mut self, pult: Float64, y50: Float64, drag_ratio: Float64, strain: Float64
    ) -> Tuple[Float64, Float64]:
        var half_strength = 0.5 * pult
        var modulus = half_strength / y50
        var n = 1.0 / 3.0
        var scale = external_call["pow", Float64](y50, n)
        var yield_strain = external_call["pow", Float64](
            half_strength / (modulus * scale), 1.0 / (1.0 - n)
        )
        var theta = half_strength * n / scale
        var stress = 0.0
        var tangent = 0.0
        var log_two = log(Float64(2.0))
        for i in range(2):
            var sign = -1.0 if i == 0 else 1.0
            var force = modulus * (strain - self.offsets[i])
            var stiffness = modulus
            if strain == 0.0:
                force = 0.0
            elif sign * strain - yield_strain < 1.0e-16 and self.strengths[i] == 0.0:
                force = modulus * strain
                self.offsets[i] = 0.0
            elif sign * force - self.strengths[i] >= 1.0e-16:
                force = (
                    half_strength
                    * (-1.0 if strain < 0 else 1.0)
                    * external_call["pow", Float64](abs(strain) / y50, n)
                )
                stiffness = theta * external_call["pow", Float64](abs(strain), n - 1.0)
                self.offsets[i] = strain - force / modulus
                self.strengths[i] = abs(force)
            # The reference evaluates both tangents after projecting both forces in the same direction.
            force -= (1.0 / log_two) * log(0.5 * (exp(log_two * force) + 1.0))
            tangent += stiffness / (external_call["pow", Float64](2.0, force) + 1.0)
            stress += 1.0 if force > 1.0e10 else force

        var drag = 1.0e6 * (strain - self.drag_offset)
        var excess = abs(drag) - pult * drag_ratio
        if excess <= 1.0e-16:
            tangent += 1.0e6
        else:
            var increment = excess / 1.0e6
            self.drag_offset += increment * (-1.0 if drag < 0.0 else 1.0)
            drag *= 1.0 - increment * 1.0e6 / abs(drag)
        return (stress + drag, tangent)
