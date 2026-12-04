from std.math import exp, log, pow


@fieldwise_init
struct TDConcreteStressIncrement(ImplicitlyCopyable):
    var time: Float32
    var stress: Float32


@fieldwise_init
struct TDConcreteDeformation(ImplicitlyCopyable):
    var basic_creep: Float64
    var drying_creep: Float64
    var basic_shrinkage: Float64
    var drying_shrinkage: Float64


struct TDConcreteHistory(Copyable, Movable):
    var increments: List[TDConcreteStressIncrement]
    var committed: TDConcreteDeformation
    var trial: TDConcreteDeformation
    var trial_time: Float64
    var cached_time: Optional[Float64]
    var cached_deformation: TDConcreteDeformation
    var reuse_response: Bool
    var trial_mechanical_strain: Float64
    var committed_mechanical_strain: Float64
    var creep_enabled: Bool
    var committed_min_compression: Float64
    var trial_min_compression: Float64
    var committed_max_tension: Float64
    var trial_max_tension: Float64
    var tension_reload_modulus: Float64
    var committed_crack: Bool
    var trial_crack: Bool

    def __init__(out self, modulus: Float64):
        self.increments = []
        self.committed = TDConcreteDeformation(0.0, 0.0, 0.0, 0.0)
        self.trial = self.committed
        self.trial_time = 0.0
        self.cached_time = None
        self.cached_deformation = self.committed
        self.reuse_response = False
        self.trial_mechanical_strain = 0.0
        self.committed_mechanical_strain = 0.0
        self.creep_enabled = False
        self.committed_min_compression = 0.0
        self.trial_min_compression = 0.0
        self.committed_max_tension = 0.0
        self.trial_max_tension = 0.0
        self.tension_reload_modulus = modulus
        self.committed_crack = False
        self.trial_crack = False

    def __init__(out self, *, copy: Self):
        self.increments = copy.increments.copy()
        self.committed = copy.committed
        self.trial = copy.trial
        self.trial_time = copy.trial_time
        self.cached_time = copy.cached_time
        self.cached_deformation = copy.cached_deformation
        self.reuse_response = copy.reuse_response
        self.trial_mechanical_strain = copy.trial_mechanical_strain
        self.committed_mechanical_strain = copy.committed_mechanical_strain
        self.creep_enabled = copy.creep_enabled
        self.committed_min_compression = copy.committed_min_compression
        self.trial_min_compression = copy.trial_min_compression
        self.committed_max_tension = copy.committed_max_tension
        self.trial_max_tension = copy.trial_max_tension
        self.tension_reload_modulus = copy.tension_reload_modulus
        self.committed_crack = copy.committed_crack
        self.trial_crack = copy.trial_crack

    def _time_deformation(
        self, parameters: List[Float64], model_code: Bool
    ) -> TDConcreteDeformation:
        var deformation = TDConcreteDeformation(0.0, 0.0, 0.0, 0.0)
        var time = self.trial_time
        var drying_age = time - parameters[7]
        var modulus = parameters[6]
        if model_code:
            deformation.basic_shrinkage = -abs(parameters[8]) * (
                1.0 - exp(-0.2 * parameters[9] * pow(time, 0.5))
            )
            if drying_age >= 0.0:
                deformation.drying_shrinkage = (
                    -abs(parameters[10])
                    * pow(drying_age, 0.5)
                    / pow(parameters[11] + drying_age, 0.5)
                )
            for increment in self.increments:
                var age = Float64(increment.time)
                var duration = time - age
                var adjusted_age = age * pow(9.0 / (2.0 + pow(age, 1.2)) + 1.0, parameters[17])
                var phi_basic = abs(parameters[12]) * log(
                    pow(30.0 / adjusted_age + 0.035, 2.0) * (duration / parameters[13]) + 1.0
                )
                var exponent = 1.0 / (2.3 + 3.5 / pow(adjusted_age, 0.5))
                var phi_drying = (
                    abs(parameters[14])
                    / (0.1 + pow(adjusted_age, 0.2))
                    * pow(duration, exponent)
                    / pow(parameters[15] + duration, exponent)
                )
                deformation.basic_creep += Float64(Float32(phi_basic) * increment.stress) / modulus
                deformation.drying_creep += (
                    Float64(Float32(phi_drying) * increment.stress) / modulus
                )
        else:
            if drying_age >= 0.0:
                deformation.basic_shrinkage = (
                    drying_age / (parameters[9] + drying_age) * -abs(parameters[8])
                )
            for increment in self.increments:
                var duration = pow(time - Float64(increment.time), parameters[12])
                var maturity = (1.25 * pow(Float64(increment.time) - parameters[16], -0.118)) / (
                    1.25 * pow(parameters[10], -0.118)
                )
                var phi = duration / (parameters[13] + duration) * abs(parameters[11]) * maturity
                deformation.basic_creep += Float64(Float32(phi) * increment.stress) / modulus
        return deformation

    def evaluate(
        mut self,
        parameters: List[Float64],
        strain: Float64,
        previous_tangent: Float64,
        model_code: Bool,
        nonlinear: Bool,
    ) -> Tuple[Float64, Float64]:
        if self.trial_time - parameters[16] < 2.0 - 0.0001:
            self.trial = TDConcreteDeformation(0.0, 0.0, 0.0, 0.0)
            self.trial_mechanical_strain = 0.0
            return (0.0, previous_tangent)
        var committed_time = 0.0 if not len(self.increments) else Float64(
            self.increments[len(self.increments) - 1].time
        )
        self.trial = self.committed
        # Domain::addElement runs a material update before the first analysis commit.
        if (
            self.creep_enabled
            and len(self.increments)
            and abs(self.trial_time - committed_time) > 0.0001
        ):
            if not self.cached_time or self.cached_time.value() != self.trial_time:
                self.cached_deformation = self._time_deformation(parameters, model_code)
                self.cached_time = self.trial_time
            self.trial = self.cached_deformation
        var mechanical = strain - self.trial.basic_creep - self.trial.drying_creep
        mechanical -= self.trial.basic_shrinkage
        mechanical -= self.trial.drying_shrinkage
        self.trial_mechanical_strain = mechanical
        self.trial_min_compression = self.committed_min_compression
        self.trial_max_tension = self.committed_max_tension
        self.trial_crack = self.committed_crack
        var modulus = parameters[4]
        if mechanical <= self.trial_min_compression:
            self.trial_min_compression = mechanical
            self.trial_crack = False
        if mechanical < 0.0 or mechanical <= self.trial_min_compression:
            if not nonlinear:
                return (modulus * mechanical, modulus)
            var peak_force = -abs(parameters[0])
            var peak_strain = 2.0 * peak_force / modulus
            if mechanical >= peak_strain:
                var ratio = mechanical / peak_strain
                return (peak_force * ratio * (2.0 - ratio), modulus * (1.0 - ratio))
            var residual_force = parameters[1]
            var ultimate_strain = parameters[2]
            if mechanical <= ultimate_strain:
                return (residual_force, 1.0e-10)
            return (
                (residual_force - peak_force)
                * (mechanical - peak_strain)
                / (ultimate_strain - peak_strain)
                + peak_force,
                (residual_force - peak_force) / (ultimate_strain - peak_strain),
            )
        var tensile_strength = parameters[3]
        var cracking_strain = tensile_strength / modulus
        if mechanical >= self.trial_max_tension:
            self.trial_max_tension = mechanical
            self.trial_crack = self.trial_crack or mechanical >= cracking_strain
        elif mechanical > cracking_strain or self.trial_max_tension > cracking_strain:
            return (
                self.tension_reload_modulus * mechanical,
                self.tension_reload_modulus,
            )
        if mechanical <= cracking_strain:
            return (modulus * mechanical, modulus)
        var beta = parameters[5]
        var ratio = cracking_strain / mechanical
        return (
            tensile_strength * pow(ratio, beta),
            -beta
            * cracking_strain
            * tensile_strength
            / pow(mechanical, 2.0)
            * pow(ratio, beta - 1.0),
        )

    def commit(mut self, stress: Float64, previous_stress: Float64):
        self.increments.append(
            TDConcreteStressIncrement(Float32(self.trial_time), Float32(stress - previous_stress))
        )
        self.committed = self.trial
        self.cached_time = None
        self.committed_mechanical_strain = self.trial_mechanical_strain
        self.committed_min_compression = self.trial_min_compression
        self.committed_max_tension = self.trial_max_tension
        self.committed_crack = self.trial_crack
        if self.trial_crack:
            var secant = stress / self.trial_mechanical_strain
            if secant < self.tension_reload_modulus:
                self.tension_reload_modulus = secant

    def revert(mut self):
        self.trial = self.committed
        self.trial_mechanical_strain = self.committed_mechanical_strain
        self.trial_min_compression = self.committed_min_compression
        self.trial_min_compression = self.committed_min_compression
        self.trial_max_tension = self.committed_max_tension
        self.trial_crack = self.committed_crack
