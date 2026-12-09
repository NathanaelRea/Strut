from std.math import exp
from tag_types import AnalysisAlgorithmTag
from std.collections import List

from solver.assembly.context import LagrangeGroup
from solver.run_case.helpers import _copy_nonlinear_vector
from solver.sparse_pattern import SparsePattern


struct NewtonTangent:
    comptime Current = 0
    comptime Initial = 1
    comptime NoTangent = 2
    comptime Reuse = 3


struct HallMethod:
    comptime Exponential = 0
    comptime Sigmoid = 1
    comptime Constant = 2


struct AccelerationOptions(ImplicitlyCopyable, Movable):
    var increment: Int
    var iterate: Int
    var max_dim: Int
    var terms: Int
    var cut_out: Bool
    var r1: Float64
    var r2: Float64
    var fixed_iterations: Int
    var factor_once: Bool
    var initial_weight: Float64
    var current_weight: Float64
    var hall_method: Int
    var hall_alpha: Float64
    var hall_midpoint: Float64

    def __init__(out self):
        self.increment = NewtonTangent.Current
        self.iterate = NewtonTangent.Current
        self.max_dim = 3
        self.terms = 2
        self.cut_out = False
        self.r1 = 3.5
        self.r2 = 0.3
        self.fixed_iterations = 2
        self.factor_once = False
        self.initial_weight = 0.0
        self.current_weight = 1.0
        self.hall_method = HallMethod.Constant
        self.hall_alpha = 0.01
        self.hall_midpoint = 100.0

    def tangent_weights(self, iteration: Int) -> Tuple[Float64, Float64]:
        var i_weight = self.initial_weight
        var c_weight = self.current_weight
        if self.hall_method == HallMethod.Exponential:
            i_weight *= exp(-self.hall_alpha * Float64(iteration))
            c_weight = 1.0 - i_weight
        elif self.hall_method == HallMethod.Sigmoid:
            var initial = 1.0 / (1.0 + exp(-self.hall_alpha * self.hall_midpoint))
            var weight = 1.0 / (
                1.0 + exp(self.hall_alpha * (Float64(iteration) - self.hall_midpoint))
            )
            i_weight = i_weight * weight / initial
            c_weight = 1.0 - i_weight
        return (i_weight, c_weight)

    def uses_initial(self) -> Bool:
        return (
            self.increment == NewtonTangent.Initial
            or self.iterate == NewtonTangent.Initial
            or self.initial_weight != 0.0
        )


struct SecantHistory(Movable):
    var iteration: Int
    var previous_direction: List[Float64]
    var previous_residual: List[Float64]
    var residual_change: List[Float64]

    def __init__(out self):
        self.iteration = 0
        self.previous_direction = []
        self.previous_residual = []
        self.residual_change = []

    def tangent(mut self, tag: Int, options: AccelerationOptions, iteration: Int) -> Int:
        if iteration == 0:
            self.iteration = 0
            return options.increment
        if tag == AnalysisAlgorithmTag.MillerNewton:
            return NewtonTangent.Reuse
        if tag == AnalysisAlgorithmTag.PeriodicNewton:
            var period = max(1, options.max_dim)
            # The current-tangent period begins with its counter already full.
            var offset = 1 if options.iterate == NewtonTangent.Current else 0
            if options.iterate != NewtonTangent.NoTangent and (iteration - offset) % period == 0:
                return options.iterate
            return NewtonTangent.Reuse
        if tag == AnalysisAlgorithmTag.RaphsonNewton:
            return (
                options.iterate if options.iterate
                != NewtonTangent.NoTangent else NewtonTangent.Reuse
            )
        if options.terms <= 1:
            if self.iteration > options.max_dim:
                self.iteration = 0
                if options.iterate != NewtonTangent.NoTangent:
                    return options.iterate
        elif self.iteration >= options.max_dim and options.iterate != NewtonTangent.NoTangent:
            self.iteration = 0
            return options.iterate
        return NewtonTangent.Reuse

    def accelerate(
        mut self,
        options: AccelerationOptions,
        mut direction: List[Float64],
        residual: List[Float64],
        count: Int,
    ):
        if self.iteration > 0:
            self.residual_change.resize(count, 0.0)
            var old_dot_change = 0.0
            var old_dot_residual = 0.0
            var direction_dot_change = 0.0
            for i in range(count):
                var change = residual[i] - self.previous_residual[i]
                self.residual_change[i] = change
                old_dot_change += self.previous_direction[i] * change
                old_dot_residual += self.previous_direction[i] * residual[i]
                direction_dot_change += direction[i] * change

            var inverse = 1.0 / old_dot_change
            var c = old_dot_residual * inverse
            var a = 1.0 - c
            var d = -c - a * direction_dot_change * inverse
            var ratio = d / a
            var cut_out = options.cut_out and (
                a > options.r1
                or a < 1.0 / options.r1
                or (options.terms > 1 and (ratio > options.r2 or ratio < -0.5 * options.r2))
            )
            if not cut_out:
                if options.terms <= 1:
                    for i in range(count):
                        direction[i] *= a
                elif options.terms == 2:
                    for i in range(count):
                        direction[i] = a * direction[i] + d * self.previous_direction[i]
                else:
                    # SecantAccelerator3 assigns r_1 before subtracting it
                    # from vStar, so the two r_1 products in B vanish.
                    for i in range(count):
                        direction[i] = a * direction[i] - c * self.previous_direction[i]
                        direction[i] += c * self.residual_change[i]

        _copy_nonlinear_vector(self.previous_direction, direction, count)
        _copy_nonlinear_vector(self.previous_residual, residual, count)
        self.iteration += 1


def is_accelerated_newton(tag: Int) -> Bool:
    return (
        tag == AnalysisAlgorithmTag.SecantNewton
        or tag == AnalysisAlgorithmTag.MillerNewton
        or tag == AnalysisAlgorithmTag.RaphsonNewton
        or tag == AnalysisAlgorithmTag.PeriodicNewton
    )


def apply_tangent_weights(
    mut values: List[Float64],
    initial: List[Float64],
    constraints: List[Float64],
    multiplier_slots: List[Bool],
    initial_weight: Float64,
    current_weight: Float64,
):
    """Weight the element part of a tangent, as OpenSees' HALL_TANGENT does.

    `values` and `initial` both include the penalty stiffness in `constraints`.
    Slots marked in `multiplier_slots` hold only Lagrange constraint terms.
    OpenSees adds both kinds of constraint tangent without the weights.
    """
    var has_constraints = len(constraints) > 0
    var has_multipliers = len(multiplier_slots) > 0
    for slot in range(len(values)):
        if has_multipliers and multiplier_slots[slot]:
            continue
        var constraint = constraints[slot] if has_constraints else 0.0
        var value = (values[slot] - constraint) * current_weight
        if initial_weight != 0.0:
            value += (initial[slot] - constraint) * initial_weight
        values[slot] = value + constraint


def lagrange_multiplier_slots(
    groups: List[LagrangeGroup], free_index: List[Int], pattern: SparsePattern
) -> List[Bool]:
    """Mark the pattern slots in a Lagrange multiplier row or column.

    Only Lagrange constraint elements reach the multiplier equations, so these
    slots hold constraint terms alone. Returns an empty list without groups.
    """
    var slots: List[Bool] = []
    if len(groups) == 0:
        return slots^
    var multiplier: List[Bool] = []
    multiplier.resize(pattern.n, False)
    for group in groups:
        for row in range(group.multiplier_count):
            var equation = free_index[group.multiplier_dof + row]
            if equation >= 0:
                multiplier[equation] = True
    slots.resize(pattern.value_count(), False)
    for row in range(pattern.n):
        for slot in range(pattern.row_start[row], pattern.row_start[row + 1]):
            slots[slot] = multiplier[row] or multiplier[pattern.col_index[slot]]
    return slots^


def is_weighted_newton(tag: Int) -> Bool:
    return tag in [
        AnalysisAlgorithmTag.ExpressNewton,
        AnalysisAlgorithmTag.NewtonHallM,
        AnalysisAlgorithmTag.ModifiedNewtonHall,
    ]
