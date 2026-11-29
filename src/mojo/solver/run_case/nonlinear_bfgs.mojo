from std.collections import List
from std.ffi import external_call

from solver.run_case.nonlinear_convergence import RelativeNormDispIncrOptions
from tag_types import AnalysisAlgorithmTag, NonlinearTestTypeTag


def is_bfgs(tag: Int) -> Bool:
    return (
        tag == AnalysisAlgorithmTag.BFGS
        or tag == AnalysisAlgorithmTag.BFGSInitial
        or tag == AnalysisAlgorithmTag.BFGSSecant
    )


def bfgs_update_count(count: Int) -> Int:
    # OpenSees defaults to ten and executes the inner loop at least once.
    return 10 if count == -1 else max(1, count)


def _dot(left: List[Float64], right: List[Float64], count: Int) -> Float64:
    var result = 0.0
    for i in range(count):
        result += left[i] * right[i]
    return result


def _inverse_update(
    mut direction: List[Float64],
    rhs: List[Float64],
    step: List[Float64],
    secant: List[Float64],
    curvature: Float64,
    secant_work: Float64,
    count: Int,
):
    var step_rhs = _dot(step, rhs, count)
    var secant_rhs = _dot(secant, rhs, count)
    var scale = ((1.0 + secant_work / curvature) / curvature) * step_rhs
    # Preserve the three separate vector operations in OpenSees BFGSUpdate.
    for i in range(count):
        direction[i] += step[i] * scale
        direction[i] -= (step[i] * secant_rhs) / curvature
        direction[i] -= (secant[i] * step_rhs) / curvature


struct BFGSHistory(Movable):
    var steps: List[List[Float64]]
    var secants: List[List[Float64]]
    var curvatures: List[Float64]
    var secant_work: List[Float64]
    var previous_residual: List[Float64]
    var residual_difference: List[Float64]
    var current_secant: List[Float64]
    var refresh: Bool
    var updates: Int
    var cycles: Int
    var local_first_norm: Float64
    var outer_first_norm: Float64

    def __init__(out self):
        self.steps = []
        self.secants = []
        self.curvatures = []
        self.secant_work = []
        self.previous_residual = []
        self.residual_difference = []
        self.current_secant = []
        self.refresh = True
        self.cycles = 0
        self.outer_first_norm = 0.0
        self.updates = 0
        self.local_first_norm = 0.0

    def reset_attempt(mut self):
        self.refresh = True
        self.cycles = 0
        self.outer_first_norm = 0.0
        self.updates = 0
        self.local_first_norm = 0.0

    def begin_cycle(mut self):
        self.refresh = False
        self.updates = 0
        self.local_first_norm = 0.0

    def record(
        mut self, direction: List[Float64], residual: List[Float64], count: Int, sign: Float64 = 1.0
    ):
        if len(self.steps) <= self.updates:
            self.steps.append(List[Float64]())
        ref step = self.steps[self.updates]
        step.resize(count, 0.0)
        self.previous_residual.resize(count, 0.0)
        for i in range(count):
            step[i] = direction[i]
            self.previous_residual[i] = sign * residual[i]

    def form_residual_difference(mut self, residual: List[Float64], count: Int):
        self.residual_difference.resize(count, 0.0)
        for i in range(count):
            self.residual_difference[i] = -residual[i] - (-self.previous_residual[i])

    def update(
        mut self,
        mut direction: List[Float64],
        residual: List[Float64],
        auxiliary_solution: List[Float64],
        count: Int,
    ):
        var pair = self.updates
        if len(self.secants) <= pair:
            self.secants.append(List[Float64]())
            self.curvatures.append(0.0)
            self.secant_work.append(0.0)
        ref secant = self.current_secant
        secant.resize(count, 0.0)
        for i in range(count):
            secant[i] = auxiliary_solution[i]
        for i in range(pair):
            if self.curvatures[i] < 1.0e-16:
                break
            _inverse_update(
                secant,
                self.residual_difference,
                self.steps[i],
                self.secants[i],
                self.curvatures[i],
                self.secant_work[i],
                count,
            )
        self.curvatures[pair] = _dot(self.steps[pair], self.residual_difference, count)
        self.secant_work[pair] = _dot(secant, self.residual_difference, count)
        swap(self.secants[pair], secant)
        for i in range(pair + 1):
            if self.curvatures[i] < 1.0e-16:
                break
            _inverse_update(
                direction,
                residual,
                self.steps[i],
                self.secants[i],
                self.curvatures[i],
                self.secant_work[i],
                count,
            )
        self.updates += 1

    def test(
        mut self,
        test_mode: Int,
        options: RelativeNormDispIncrOptions,
        correction: List[Float64],
        residual: List[Float64],
        count: Int,
        tol: Float64,
        max_updates: Int,
        max_cycles: Int,
    ) -> Int:
        # OpenSees tests locally after each secant correction. The outer test
        # sees the same SOE vectors only when the local test ends the cycle.
        var metric: Float64
        if test_mode == 2:
            metric = options.norm(residual, count)
        elif test_mode == 3:
            metric = 0.5 * abs(_dot(correction, residual, count))
        elif test_mode == 0:
            metric = RelativeNormDispIncrOptions(0, 0).norm(correction, count)
        else:
            metric = options.norm(correction, count)
        var relative = test_mode == NonlinearTestTypeTag.RelativeNormDispIncr
        var local_passed = metric <= tol
        if relative:
            local_passed = options.accepts(
                metric, self.local_first_norm, self.updates, max_updates, tol
            )
        if not local_passed and self.updates < max_updates:
            return -1

        self.cycles += 1
        var result = -1
        if relative:
            if options.accepts(metric, self.outer_first_norm, self.cycles, max_cycles, tol):
                result = self.cycles
        elif local_passed or (
            self.cycles >= max_cycles and (options.print_flag == 5 or options.print_flag == 6)
        ):
            result = self.cycles
        if result == -1 and self.cycles >= max_cycles:
            result = -2
        if (
            options.print_flag == 1
            or options.print_flag == 4
            or (options.print_flag == 2 and result != -1)
            or (options.print_flag == 6 and result > 0)
        ):
            var message = (
                "BFGS convergence test - iteration: "
                + String(self.cycles)
                + " current Norm: "
                + String(metric)
                + " (max: "
                + String(tol)
                + ")\n"
            )
            var bytes = message.as_bytes()
            _ = external_call["write", Int](Int32(2), bytes.unsafe_ptr(), len(bytes))
        self.refresh = True
        return result
