from std.math import ceil, floor, log10


def auto_penalty_value(stiffness: Float64, orders_of_magnitude: Float64) -> Float64:
    if stiffness <= 0.0:
        return 0.0
    var order = log10(stiffness)
    var nearest = floor(order + 0.5) if order >= 0.0 else ceil(order - 0.5)
    return 10.0 ** (nearest + orders_of_magnitude)


@fieldwise_init
struct AutoPenaltyStatistics(ImplicitlyCopyable, Movable):
    var minimum: Float64
    var maximum: Float64
    var sum: Float64
    var count: Int

    def accumulate(
        mut self,
        element: List[Float64],
        dof_count: Int,
    ) -> Float64:
        var largest = 0.0
        for j in range(dof_count):
            largest = max(largest, abs(element[j * (dof_count + 1)]))
        self.maximum = max(self.maximum, largest)
        self.minimum = self.maximum
        for j in range(dof_count):
            var value = abs(element[j * (dof_count + 1)])
            if value > 1e-12 * largest:
                self.minimum = min(self.minimum, value)
                self.sum += value
                self.count += 1
        return largest

    def average(self) -> Float64:
        return self.sum / Float64(self.count) if self.count != 0 else 0.0
