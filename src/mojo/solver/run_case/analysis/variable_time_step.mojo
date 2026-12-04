@fieldwise_init
struct VariableTimeStep(ImplicitlyCopyable, Movable):
    var minimum: Float64
    var maximum: Float64
    var desired_iterations: Int

    def next_step(self, dt: Float64, iterations: Int) -> Float64:
        # Linear leaves the convergence test at zero; OpenSees clamps the
        # resulting positive infinity to the maximum step.
        if iterations == 0:
            return self.maximum
        var next = dt * (Float64(self.desired_iterations) / Float64(iterations))
        if next < self.minimum:
            # OpenSees puts the final retry just below the minimum.
            return self.minimum - 2.220446049250313e-16
        return min(next, self.maximum)
