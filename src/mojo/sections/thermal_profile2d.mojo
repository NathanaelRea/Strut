from std.collections import Array, List


struct ThermalProfile2d(ImplicitlyCopyable, Movable):
    var count: Int
    var locations: Array[Float64, 9]
    var temperatures: Array[Float64, 9]

    def __init__(out self, *, copy: Self):
        self.count = copy.count
        self.locations = copy.locations.copy()
        self.temperatures = copy.temperatures.copy()

    def __init__(out self):
        self.count = 0
        self.locations = Array[Float64, 9](fill=0.0)
        self.temperatures = Array[Float64, 9](fill=0.0)

    def temperature_at(self, y: Float64) -> Float64:
        if self.count == 0 or y <= self.locations[0]:
            return 0.0
        for i in range(1, self.count):
            if y <= self.locations[i]:
                var fraction = (y - self.locations[i - 1]) / (
                    self.locations[i] - self.locations[i - 1]
                )
                return self.temperatures[i - 1] + fraction * (
                    self.temperatures[i] - self.temperatures[i - 1]
                )
        return 0.0

    def expand_shell_linear(mut self):
        if self.count != 2:
            return
        self.temperatures[8] = self.temperatures[1]
        self.locations[8] = self.locations[1]
        for i in range(1, 8):
            self.locations[i] = (
                self.locations[0] - Float64(i) * (self.locations[0] - self.locations[8]) / 8.0
            )
            self.temperatures[i] = (
                self.temperatures[0]
                - Float64(i) * (self.temperatures[0] - self.temperatures[8]) / 8.0
            )
        self.count = 9

    def same_profile(self, other: Self) -> Bool:
        if self.count != other.count:
            return False
        for i in range(self.count):
            if (
                self.temperatures[i] != other.temperatures[i]
                or self.locations[i] != other.locations[i]
            ):
                return False
        return True

    def scale(mut self, factor: Float64):
        for i in range(self.count):
            self.temperatures[i] *= factor


struct ThermalShellHistory(ImplicitlyCopyable, Movable):
    var times: List[Float64]
    var increments: List[Float64]

    def __init__(out self):
        self.times = []
        self.increments = []

    def __init__(out self, *, copy: Self):
        self.times = copy.times.copy()
        self.increments = copy.increments.copy()

    def sample(self, time: Float64, mut profile: ThermalProfile2d):
        if time < self.times[0]:
            for j in range(9):
                profile.temperatures[j] = self.increments[j] * time / self.times[0]
            return
        for i in range(len(self.times)):
            if time == self.times[i]:
                for j in range(9):
                    profile.temperatures[j] = self.increments[9 * i + j]
                return
            if time < self.times[i]:
                var offset = time - self.times[i - 1]
                var timestep = self.times[i] - self.times[i - 1]
                for j in range(9):
                    var first = self.increments[9 * (i - 1) + j]
                    var last = self.increments[9 * i + j]
                    profile.temperatures[j] = first + (last - first) * offset / timestep
                return
        for j in range(9):
            profile.temperatures[j] = 0.0
