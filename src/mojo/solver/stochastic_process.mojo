from std.math import cos, exp, pow, sin, sqrt

comptime MODULATOR_SIZE = 9
comptime PROCESS_PI = 3.14159265358979


struct ProcessFilter(ImplicitlyCopyable, Movable):
    var kind: Int
    var frequency: Float64
    var damping: Float64

    def __init__(out self, kind: Int, period: Float64, damping: Float64):
        self.kind = kind
        self.frequency = 2.0 * PROCESS_PI / period
        self.damping = damping

    def amplitude(self, time: Float64) -> Float64:
        if time < 0.0:
            return 0.0
        var root = sqrt(1.0 - self.damping * self.damping)
        var wd = self.frequency * root
        var decay = self.damping * self.frequency
        var angle = wd * time
        var envelope = exp(-decay * time)
        if self.kind == 0:
            return sin(angle) * envelope
        if self.kind == 1:
            return (wd * cos(angle) - decay * sin(angle)) * envelope
        if self.kind == 2:
            return (
                decay * decay * sin(angle) - 2.0 * decay * wd * cos(angle) - wd * wd * sin(angle)
            ) * envelope
        return -(self.frequency / root * sin(angle) + 2.0 * decay * cos(angle)) * envelope


struct ProcessModulator(ImplicitlyCopyable, Movable):
    var kind: Int
    var filter: ProcessFilter
    var data: SIMD[DType.float64, 8]

    def __init__(out self, kind: Int, filter: ProcessFilter, data: SIMD[DType.float64, 8]):
        self.kind = kind
        self.filter = filter
        self.data = data

    def amplitude(self, time: Float64) -> Float64:
        if self.kind == 0:
            return self.data[0]
        if self.kind == 1:
            return self.data[0] * pow(time, self.data[1]) * exp(-self.data[2] * time)
        if self.kind == 2:
            var amplitude = self.data[4]
            if time < self.data[0]:
                return 0.0
            if time < self.data[1]:
                return amplitude / (self.data[1] - self.data[0]) * (time - self.data[0])
            if time < self.data[2]:
                return amplitude
            if time < self.data[3]:
                return amplitude - amplitude / (self.data[3] - self.data[2]) * (time - self.data[2])
            return 0.0
        if time < 0.0:
            return 0.0
        if time < self.data[0]:
            return time * time / 25.0
        if time < self.data[1]:
            return 1.0
        return exp(-0.5 * (time - 10.0))


struct ProcessSpectrum(Movable):
    var kind: Int
    var data: List[Float64]

    def __init__(out self, kind: Int, var data: List[Float64]):
        self.kind = kind
        self.data = data^

    def maximum(self) -> Float64:
        return self.data[len(self.data) - 2] if self.kind == 2 else self.data[1]

    def amplitude(self, frequency: Float64) -> Float64:
        if frequency < self.data[0] or frequency > self.maximum():
            return 0.0
        if self.kind == 0:
            return self.data[2]
        if self.kind == 1:
            var peak = self.data[3]
            var sigma = 0.07 if frequency < peak else 0.09
            var difference = frequency - peak
            var power = exp(-difference * difference / (2.0 * sigma * sigma * peak * peak))
            return (
                pow(self.data[4], power)
                * self.data[2]
                * pow(frequency, -5.0)
                * exp(-1.25 * pow(frequency / peak, -4.0))
            )
        for i in range(2, len(self.data), 2):
            if frequency <= self.data[i]:
                var dx = self.data[i] - self.data[i - 2]
                var dy = self.data[i + 1] - self.data[i - 1]
                return dy / dx * (frequency - self.data[i - 2]) + self.data[i - 1]
        return self.data[1]


struct StochasticDefinitions:
    var filters: Dict[Int, ProcessFilter]
    var modulators: Dict[Int, ProcessModulator]
    var spectra: Dict[Int, ProcessSpectrum]
    var generator_defined: Bool
    var parameters: Dict[Int, Tuple[Int, Int]]

    def __init__(out self):
        self.filters = {}
        self.modulators = {}
        self.spectra = {}
        self.generator_defined = False
        self.parameters = {}

    def clear_definitions(mut self):
        self.filters.clear()
        self.modulators.clear()
        self.spectra.clear()
        self.generator_defined = False
