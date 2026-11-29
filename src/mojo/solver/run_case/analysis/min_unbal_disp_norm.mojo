from solver.run_case.analysis.static_step_size import adapt_static_increment


@fieldwise_init
struct MinUnbalDispNormState(ImplicitlyCopyable, Movable):
    var predictor_increment: Float64
    var updates: Int
    var determinant_sign: Float64


@fieldwise_init
struct MinUnbalDispNorm(ImplicitlyCopyable, Movable):
    var increment: Float64
    var desired_updates: Int
    var minimum: Float64
    var maximum: Float64
    var use_determinant: Bool

    def __init__(out self):
        self = MinUnbalDispNorm(0.0, 1, 0.0, 0.0, False)

    def initial_state(self) -> MinUnbalDispNormState:
        return MinUnbalDispNormState(self.increment, self.desired_updates, 1.0)

    def predict(
        self,
        mut state: MinUnbalDispNormState,
        previous_increment: Float64,
        determinant_sign: Float64,
    ) -> Float64:
        var increment = adapt_static_increment(
            state.predictor_increment,
            self.desired_updates,
            state.updates,
            self.minimum,
            self.maximum,
        )

        state.predictor_increment = increment
        state.updates = 0
        if self.use_determinant:
            increment *= determinant_sign * state.determinant_sign
            state.determinant_sign = determinant_sign
        elif previous_increment < 0.0:
            increment = -increment
        return increment

    def correct(self, direction: List[Float64], residual: List[Float64]) -> Optional[Float64]:
        var projection = 0.0
        var norm_squared = 0.0
        for i in range(len(direction)):
            projection += direction[i] * residual[i]
            norm_squared += direction[i] * direction[i]
        if norm_squared == 0.0:
            return None
        return -projection / norm_squared
