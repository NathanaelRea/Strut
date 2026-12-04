from std.math import pow


@fieldwise_init
struct CreepStressIncrement(ImplicitlyCopyable):
    var time: Float64
    var stress: Float64


struct CreepWrapperHistory(Copyable, Movable):
    var increments: List[CreepStressIncrement]
    var trial_time: Float64
    var creep_enabled: Bool
    var reuse_response: Bool
    var trial_creep: Float64
    var trial_shrinkage: Float64
    var committed_creep: Float64
    var committed_shrinkage: Float64
    var committed_creep_stress: Float64
    var evaluated: Bool
    var revised: Bool

    def __init__(out self, revised: Bool):
        self.increments = []
        self.trial_time = 0.0
        self.creep_enabled = False
        self.reuse_response = False
        self.trial_creep = 0.0
        self.trial_shrinkage = 0.0
        self.committed_creep = 0.0
        self.committed_shrinkage = 0.0
        self.committed_creep_stress = 0.0
        self.evaluated = False
        self.revised = revised

    def __init__(out self, *, copy: Self):
        self.increments = copy.increments.copy()
        self.trial_time = copy.trial_time
        self.creep_enabled = copy.creep_enabled
        self.reuse_response = copy.reuse_response
        self.trial_creep = copy.trial_creep
        self.trial_shrinkage = copy.trial_shrinkage
        self.committed_creep = copy.committed_creep
        self.committed_shrinkage = copy.committed_shrinkage
        self.committed_creep_stress = copy.committed_creep_stress
        self.evaluated = copy.evaluated
        self.revised = copy.revised

    def mechanical_strain(
        mut self, parameters: List[Float64], modulus: Float64, strain: Float64
    ) -> Optional[Float64]:
        var time = self.trial_time
        if not self.revised and time - parameters[7] < 2.0 - 1.0e-4:
            self.trial_creep = 0.0
            self.trial_shrinkage = 0.0
            self.evaluated = True
            return None
        var last_time = self.increments[len(self.increments) - 1].time if len(
            self.increments
        ) else 0.0
        if not self.creep_enabled or abs(time - last_time) <= 1.0e-4:
            self.trial_creep = self.committed_creep
            self.trial_shrinkage = self.committed_shrinkage
        elif not self.evaluated:
            var since_drying = time - parameters[0]
            self.trial_shrinkage = (
                since_drying / (parameters[2] + since_drying) * parameters[1] if since_drying
                >= 0.0 else 0.0
            )
            self.trial_creep = 0.0
            var reference_age = pow(parameters[3], -0.118)
            for increment in self.increments:
                var duration = time - increment.time
                if self.revised and duration <= 0.0:
                    continue
                var age = pow(duration, parameters[5])
                var phi = (
                    age
                    / (parameters[6] + age)
                    * parameters[4]
                    * pow(increment.time - parameters[7], -0.118)
                    / reference_age
                )
                if self.revised:
                    self.trial_creep += phi * increment.stress / modulus
                else:
                    self.trial_creep += Float64(Float32(phi) * Float32(increment.stress)) / modulus
        self.evaluated = True
        return strain - self.trial_creep - self.trial_shrinkage

    def commit(mut self, stress: Float64, previous: Float64):
        if self.revised:
            if self.creep_enabled and abs(stress - self.committed_creep_stress) > 1.0e-12:
                self.increments.append(
                    CreepStressIncrement(self.trial_time, stress - self.committed_creep_stress)
                )
                self.committed_creep_stress = stress
        else:
            self.increments.append(
                CreepStressIncrement(
                    Float64(Float32(self.trial_time)), Float64(Float32(stress - previous))
                )
            )
        self.committed_creep = self.trial_creep
        self.committed_shrinkage = self.trial_shrinkage
        self.evaluated = False

    def revert(mut self):
        self.trial_creep = self.committed_creep
        self.trial_shrinkage = self.committed_shrinkage
        if self.revised:
            self.evaluated = False
