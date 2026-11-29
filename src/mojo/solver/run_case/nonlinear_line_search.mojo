from std.collections import List

from solver.simd_contiguous import dot_float64_contiguous


struct LineSearchKind:
    comptime InitialInterpolated = 0
    comptime Bisection = 1
    comptime Secant = 2
    comptime RegulaFalsi = 3


@fieldwise_init
struct LineSearchOptions(ImplicitlyCopyable, Movable):
    var kind: Int
    var tol: Float64
    var max_iters: Int
    var min_eta: Float64
    var max_eta: Float64
    var print_flag: Int


struct LineSearch(Movable):
    var options: LineSearchOptions
    var s0: Float64
    var ratio0: Float64
    var ratio: Float64
    var eta: Float64
    var solution_eta: Float64
    var upper_eta: Float64
    var lower_eta: Float64
    var upper_s: Float64
    var lower_s: Float64
    var iterations: Int
    var bracketing: Bool
    var finished: Bool

    def __init__(out self, options: LineSearchOptions, enabled: Bool, s0: Float64, s1: Float64):
        self.options = options
        self.s0 = s0
        self.ratio0 = abs(s1 / s0) if enabled and s0 != 0.0 else 0.0
        self.ratio = self.ratio0
        self.eta = 1.0
        self.solution_eta = 1.0
        self.upper_eta = 1.0
        self.lower_eta = 0.0
        self.upper_s = s1
        self.lower_s = s0
        self.iterations = 0
        self.bracketing = (
            options.kind == LineSearchKind.Bisection or options.kind == LineSearchKind.RegulaFalsi
        )
        self.finished = (
            not enabled
            or self.ratio <= options.tol
            or (options.kind != LineSearchKind.InitialInterpolated and s1 == s0)
        )
        if not self.finished and options.print_flag == 0:
            print("NewtonLineSearch initial eta", self.eta, "ratio", self.ratio)

    def next_delta(mut self) -> Float64:
        if self.finished:
            return 0.0
        if self.bracketing and self.upper_s * self.lower_s > 0.0:
            if self.upper_eta < self.options.max_eta:
                var delta = 3.0 * self.eta
                self.eta = self.eta * 4.0
                return delta
            # The unbracketed search restores the initial full correction.
            self.finished = True
            return 1.0 - self.eta
        self.bracketing = False
        if self.ratio <= self.options.tol or self.iterations >= self.options.max_iters:
            return 0.0

        var kind = self.options.kind
        var eta: Float64
        if kind == LineSearchKind.InitialInterpolated:
            eta = self.eta * (self.s0 / (self.s0 - self.upper_s))
        elif kind == LineSearchKind.Bisection:
            eta = (self.upper_eta + self.lower_eta) * 0.5
        else:
            eta = self.upper_eta - self.upper_s * (self.lower_eta - self.upper_eta) / (
                self.lower_s - self.upper_s
            )
        if kind != LineSearchKind.Bisection:
            if eta > self.options.max_eta:
                eta = self.options.max_eta
            if self.ratio > self.ratio0:
                eta = 1.0
            if eta < self.options.min_eta:
                eta = self.options.min_eta
        self.solution_eta = eta if eta != 0.0 else 1.0
        var delta = eta - self.eta
        self.eta = eta
        self.iterations += 1
        return delta

    def evaluate(mut self, direction: List[Float64], residual: List[Float64], count: Int):
        if self.finished:
            return
        var s = dot_float64_contiguous(direction, residual, count)
        self.ratio = abs(s / self.s0)
        if self.options.print_flag == 0:
            print("NewtonLineSearch eta", self.eta, "ratio", self.ratio)

        if self.bracketing:
            self.upper_eta = self.eta
            self.upper_s = s
            # OpenSees leaves the SOE correction unscaled on this early exit.
            self.finished = self.ratio < self.options.tol
        elif self.options.kind == LineSearchKind.InitialInterpolated:
            self.upper_s = s
        elif self.options.kind == LineSearchKind.Secant:
            self.lower_eta = self.upper_eta
            self.lower_s = self.upper_s
            self.upper_eta = self.eta
            self.upper_s = s
            self.finished = self.lower_s == self.upper_s
        else:
            var product = s * self.upper_s
            if product < 0.0:
                self.lower_eta = self.eta
                self.lower_s = s
            elif product > 0.0:
                self.upper_eta = self.eta
                self.upper_s = s
            self.finished = product == 0.0 or self.lower_s == self.upper_s
