from std.math import sqrt
from std.os import abort
from std.ffi import external_call

from solver.simd_contiguous import dot_float64_contiguous
from tag_types import NonlinearTestTypeTag


def nonlinear_test_mode(tag: Int, name: String, label: String) -> Int:
    if tag == NonlinearTestTypeTag.Unknown:
        abort("unsupported " + label + " test_type: " + name)
    return tag


def test_needs_updated_residual(tag: Int) -> Bool:
    return (
        tag == NonlinearTestTypeTag.EnergyIncr
        or tag == NonlinearTestTypeTag.RelativeEnergyIncr
        or tag == NonlinearTestTypeTag.RelativeNormUnbalance
        or tag == NonlinearTestTypeTag.NormDispAndUnbalance
        or tag == NonlinearTestTypeTag.NormDispOrUnbalance
    )


def _vector_norm(vector: List[Float64], count: Int, norm_type: Int) -> Float64:
    # OpenSees Vector::pNorm accumulates in equation order.
    var value = 0.0
    if norm_type == 2:
        for i in range(count):
            value += vector[i] * vector[i]
        return sqrt(value)
    if norm_type <= 0:
        for i in range(count):
            var entry = abs(vector[i])
            if entry > value:
                value = entry
        return value
    if norm_type == 1:
        for i in range(count):
            value += abs(vector[i])
        return value
    var power = Float64(norm_type)
    for i in range(count):
        value += external_call["pow", Float64](abs(vector[i]), power)
    return external_call["pow", Float64](value, 1.0 / power)


struct ConvergenceTestOptions(ImplicitlyCopyable, Movable):
    var norm_type: Int
    var print_flag: Int
    var unbalance_tol: Float64
    var max_incr: Int
    var max_tol: Float64

    def __init__(
        out self,
        norm_type: Int = 2,
        print_flag: Int = 0,
        unbalance_tol: Float64 = 0.0,
        max_incr: Int = -1,
        max_tol: Float64 = 1.7e307,
    ):
        self.norm_type = norm_type
        self.print_flag = print_flag
        self.unbalance_tol = unbalance_tol
        self.max_incr = max_incr
        self.max_tol = max_tol

    def norm(self, vector: List[Float64], count: Int) -> Float64:
        return _vector_norm(vector, count, self.norm_type)

    def accepts_at_limit(self) -> Bool:
        return self.print_flag == 5 or self.print_flag == 6


struct ConvergenceTestState(Movable):
    var denominator: Float64
    var previous_disp: Float64
    var previous_residual: Float64
    var increases: Int
    var metric: Float64

    def __init__(out self, initial_unbalance: Float64 = 0.0):
        self.denominator = initial_unbalance
        self.previous_disp = 0.0
        self.previous_residual = 0.0
        self.increases = 0
        self.metric = 0.0

    def residual_result(
        mut self,
        options: ConvergenceTestOptions,
        norm: Float64,
        iteration: Int,
        limit: Int,
        tol: Float64,
    ) -> Int:
        if iteration > 1 and self.previous_residual < norm:
            self.increases += 1
        self.previous_residual = norm
        self.metric = norm
        var max_incr = options.max_incr if options.max_incr >= 0 else limit
        var reached_limit = iteration >= limit or self.increases >= max_incr
        if norm <= tol or (reached_limit and options.accepts_at_limit()):
            return max(1, iteration)
        if reached_limit or norm > options.max_tol:
            return -2
        return -1

    def evaluate(
        mut self,
        tag: Int,
        options: ConvergenceTestOptions,
        correction: List[Float64],
        residual: List[Float64],
        count: Int,
        iteration: Int,
        limit: Int,
        tol: Float64,
    ) -> Int:
        if tag == NonlinearTestTypeTag.FixedNumIter:
            return iteration if iteration == limit else -1
        if tag == NonlinearTestTypeTag.NormUnbalance:
            return self.residual_result(
                options, options.norm(residual, count), iteration, limit, tol
            )
        var measure: Float64
        if tag == NonlinearTestTypeTag.EnergyIncr or tag == NonlinearTestTypeTag.RelativeEnergyIncr:
            measure = 0.5 * abs(dot_float64_contiguous(correction, residual, count))
        elif tag == NonlinearTestTypeTag.RelativeNormUnbalance:
            measure = options.norm(residual, count)
        elif tag == NonlinearTestTypeTag.MaxDispIncr:
            measure = _vector_norm(correction, count, 0)
        else:
            measure = options.norm(correction, count)
        self.metric = measure
        if (
            tag == NonlinearTestTypeTag.RelativeNormDispIncr
            or tag == NonlinearTestTypeTag.RelativeEnergyIncr
        ):
            if iteration == 1:
                self.denominator = measure
            if self.denominator != 0.0:
                measure /= self.denominator
        elif tag == NonlinearTestTypeTag.RelativeNormUnbalance:
            if self.denominator != 0.0:
                measure /= self.denominator
        elif tag == NonlinearTestTypeTag.RelativeTotalNormDispIncr:
            self.denominator += measure
            if self.denominator != 0.0:
                measure /= self.denominator

        var passed = measure <= tol
        var reached_limit = iteration >= limit
        if (
            tag == NonlinearTestTypeTag.NormDispAndUnbalance
            or tag == NonlinearTestTypeTag.NormDispOrUnbalance
        ):
            var imbalance = options.norm(residual, count)
            var growing_disp = measure > self.previous_disp
            var growing_residual = imbalance > self.previous_residual
            var passes_unbalance = imbalance <= options.unbalance_tol
            if tag == NonlinearTestTypeTag.NormDispAndUnbalance:
                passed = passed and passes_unbalance
                self.increases += Int(iteration > 1 and (growing_disp or growing_residual))
            else:
                passed = passed or passes_unbalance
                self.increases += Int(iteration > 1 and growing_disp and growing_residual)
            self.previous_disp = measure
            self.previous_residual = imbalance
            var max_incr = options.max_incr if options.max_incr >= 0 else limit
            reached_limit = reached_limit or self.increases > max_incr
        if passed or (reached_limit and options.accepts_at_limit()):
            return iteration
        if reached_limit or (
            (tag == NonlinearTestTypeTag.NormDispIncr or tag == NonlinearTestTypeTag.EnergyIncr)
            and measure > options.max_tol
        ):
            return -2
        return -1


def line_search_required(
    tag: Int,
    options: ConvergenceTestOptions,
    correction: List[Float64],
    residual: List[Float64],
    count: Int,
    tol: Float64,
) -> Bool:
    var initial = (
        options.norm(residual, count) if tag == NonlinearTestTypeTag.RelativeNormUnbalance else 0.0
    )
    var probe = ConvergenceTestState(initial)
    return probe.evaluate(tag, options, correction, residual, count, 1, 10, tol) < 1
