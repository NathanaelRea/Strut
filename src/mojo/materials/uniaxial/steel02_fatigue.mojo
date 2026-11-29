from std.math import pow

from materials.uniaxial.fatigue import FatigueHistory, FatigueParameters


struct Steel02FatigueHistory(ImplicitlyCopyable, Movable):
    var cycles: FatigueHistory
    var reduction_factor: Float64
    var reduction: Float64
    var committed_reduction: Float64

    def __init__(
        out self, cd: Float64, cf: Float64, alpha: Float64, minimum: Float64, maximum: Float64
    ):
        self.cycles = FatigueHistory()
        self.cycles.params = FatigueParameters(1.0, cf, -alpha, minimum, maximum)
        self.reduction_factor = pow(cf / cd, 1.0 / alpha)
        self.reduction = self.reduction_factor * 0.0
        self.committed_reduction = self.reduction

    def commit(mut self, strain: Float64, stress: Float64):
        if self.cycles.failed:
            return
        self.cycles.trial_strain = strain
        var counted = self.cycles.commit_counting_cycles(stress)
        if counted:
            self.reduction = self.reduction_factor * counted.value()
        if not self.cycles.failed:
            self.committed_reduction = self.reduction

    def revert(mut self):
        # OpenSees retains committed strength loss but never saves its
        # committed rainflow counters.
        var params = self.cycles.params
        self.cycles = FatigueHistory()
        self.cycles.params = params
        self.reduction = self.committed_reduction
