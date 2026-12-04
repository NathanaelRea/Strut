from std.math import exp


def _direction(value: Float64) -> Int:
    return 0 if value > 0.0 else 1


struct LinearYieldCycle(ImplicitlyCopyable):
    var parameters: SIMD[DType.float64, 4]
    var factor: Float64
    var committed_factor: Float64
    var residual: Float64
    var reference_force: Float64
    var reference_deformation: Float64
    var force: Float64
    var deformation: Float64
    var committed_force: Float64
    var committed_deformation: Float64
    var unloading: Bool
    var loading: Bool
    var committed_loading: Bool
    var yielding: Bool
    var first_yield: SIMD[DType.bool, 2]
    var yield_deformation: SIMD[DType.float64, 2]
    var peak_deformation: SIMD[DType.float64, 2]
    var peak_plastic_deformation: SIMD[DType.float64, 2]
    var task_active: Bool
    var task_end: Float64
    var task_distance: Float64

    def __init__(out self, parameters: SIMD[DType.float64, 4]):
        self.parameters = parameters
        self.factor = 1.0
        self.committed_factor = 1.0
        self.residual = 1.0
        self.reference_force = 1.0
        self.reference_deformation = 1.0
        self.force = 0.0
        self.deformation = 0.0
        self.committed_force = 0.0
        self.committed_deformation = 0.0
        self.unloading = False
        self.loading = True
        self.committed_loading = True
        self.yielding = False
        self.first_yield = SIMD[DType.bool, 2](fill=False)
        self.yield_deformation = SIMD[DType.float64, 2](0.0)
        self.peak_deformation = SIMD[DType.float64, 2](0.0)
        self.peak_plastic_deformation = SIMD[DType.float64, 2](0.0)
        self.task_active = False
        self.task_end = 0.0
        self.task_distance = 0.0

    def stiffness_factor(mut self) -> Float64:
        self.factor = max(0.05, self.factor)
        if self.unloading and self.committed_loading:
            self.factor = self.residual
        return self.factor

    def update(mut self, force: Float64, deformation: Float64, yielding: Bool):
        if not self.first_yield[0] and not self.first_yield[1]:
            self.reference_force = force
            self.reference_deformation = deformation
        self.force = force / self.reference_force if self.reference_force != 0.0 else 0.0
        self.deformation = (
            deformation / self.reference_deformation if self.reference_deformation != 0.0 else 0.0
        )
        self.yielding = yielding
        self.unloading = (
            abs(self.force) < abs(self.committed_force)
            and abs(self.deformation) < abs(self.committed_deformation)
            and _direction(self.force) == _direction(self.committed_force)
        )
        self.loading = not self.unloading and self.force * self.committed_force >= 0.0

    def _begin_cycle(mut self):
        var end = _direction(self.deformation - self.committed_deformation)
        self.task_end = self.peak_deformation[end] if self.first_yield[
            end
        ] else self.yield_deformation[end]
        self.task_distance = abs(self.deformation - self.task_end)
        self.factor = self.residual

    def commit(mut self, plastic: Float64, natural_rotation: Float64):
        var deformation = self.deformation
        var direction = _direction(deformation)
        if deformation != 0.0 and self.yielding and not self.first_yield[direction]:
            self.first_yield[direction] = True
            self.yield_deformation[direction] = deformation
            if not self.first_yield[1 - direction]:
                self.yield_deformation[1 - direction] = -deformation
        if abs(deformation) > abs(self.peak_deformation[direction]):
            self.peak_deformation[direction] = deformation
        if deformation != 0.0 and not self.first_yield[direction]:
            self.factor = 1.0
        elif abs(deformation - self.committed_deformation) < 1.0e-10:
            self.loading = True
            self.unloading = False
            self.factor = self.committed_factor
        elif self.unloading and self.committed_loading and self.force * self.committed_force > 0.0:
            self.task_active = True
            self._begin_cycle()
        elif self.task_active:
            if abs(deformation) >= abs(self.task_end) and _direction(deformation) == _direction(
                self.task_end
            ):
                self.task_active = False
                self.factor = self.committed_factor
            else:
                var distance = abs(deformation - self.task_end)
                if distance > self.task_distance:
                    self._begin_cycle()
                else:
                    self.factor = self.residual
                    self.task_distance = distance
        else:
            self.factor = self.committed_factor
        self.committed_factor = self.factor
        self.committed_loading = self.loading
        self.committed_force = self.force
        self.committed_deformation = self.deformation
        var plastic_direction = _direction(natural_rotation)
        self.peak_plastic_deformation[plastic_direction] = max(
            self.peak_plastic_deformation[plastic_direction],
            plastic,
        )
        self.residual = min(
            1.0,
            exp(
                -self.parameters[1]
                * self.peak_plastic_deformation[plastic_direction]
                / self.parameters[0]
            )
            + self.parameters[2],
        )
