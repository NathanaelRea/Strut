from std.math import exp


@fieldwise_init
struct ASDSteel1DProperties(ImplicitlyCopyable, Movable):
    var modulus: Float64
    var yield_stress: Float64
    var ultimate_strain: Float64
    var hardening_first: Float64
    var hardening_second: Float64
    var recovery_first: Float64
    var recovery_second: Float64
    var blend: Float64
    var implex: Bool
    var control: Bool
    var tolerance: Float64
    var minimum_step: Float64
    var regularize: Bool
    var fracture: Bool
    var radius: Float64

    def __init__(out self, modulus: Float64, values: List[Float64]):
        var ey = values[0] / modulus
        var eu = values[1] / modulus
        var h = (1.0 / 400.0) / values[2]
        var r = h / (eu - ey)
        self.modulus = modulus
        self.yield_stress = values[0]
        self.ultimate_strain = values[2]
        self.hardening_first = h * modulus * 0.9
        self.hardening_second = h * modulus * 50.0 * (1.0 - 0.9)
        self.recovery_first = r
        self.recovery_second = r * 50.0
        self.blend = values[3]
        self.implex = values[4] != 0.0
        self.control = values[5] != 0.0
        self.tolerance = values[6]
        self.minimum_step = values[7]
        self.regularize = values[8] != 0.0
        self.fracture = values[9] != 0.0
        self.radius = values[10]


@fieldwise_init
struct ASDSteel1DPoint(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64
    var tangent: Float64
    var backstress_first: Float64
    var backstress_second: Float64
    var tensile_plastic: Float64
    var plastic_multiplier: Float64
    var flow: Float64
    var converged: Bool


def _sign(value: Float64) -> Float64:
    return 0.0 if value == 0.0 else (1.0 if value > 0.0 else -1.0)


def _backstress(
    old: Float64, hardening: Float64, recovery: Float64, direction: Float64, increment: Float64
) -> Float64:
    var limit = direction * hardening / recovery
    return limit - (limit - old) * exp(-recovery * increment)


struct ASDSteel1DHistory(ImplicitlyCopyable, Movable):
    var properties: ASDSteel1DProperties
    var steel_trial: ASDSteel1DPoint
    var steel_committed: ASDSteel1DPoint
    var strain: Float64
    var stress: Float64
    var tangent: Float64
    var committed_strain: Float64
    var committed_stress: Float64
    var previous_multiplier: Float64
    var flow: Float64
    var dt: Float64
    var committed_dt: Float64
    var initial_dt: Float64
    var error: Float64
    var energy: Float64
    var fracture_damage: Float64
    var anchor_length: Float64
    var element_length: Float64
    var committed_once: Bool
    var failed: Bool

    def __init__(out self, modulus: Float64, parameters: List[Float64]):
        self.properties = ASDSteel1DProperties(modulus, parameters)
        self.steel_trial = ASDSteel1DPoint(0.0, 0.0, modulus, 0.0, 0.0, 0.0, 0.0, 0.0, True)
        self.steel_committed = self.steel_trial
        self.strain = 0.0
        self.stress = 0.0
        self.tangent = modulus
        self.committed_strain = 0.0
        self.committed_stress = 0.0
        self.previous_multiplier = 0.0
        self.flow = 0.0
        self.dt = 0.0
        self.committed_dt = 0.0
        self.initial_dt = 0.0
        self.error = 0.0
        self.energy = 0.0
        self.fracture_damage = 0.0
        self.anchor_length = 0.0
        self.element_length = 2.0
        self.committed_once = False
        self.failed = False

    def begin_trial(mut self, strain: Float64, dt: Float64):
        self.strain = strain
        self.dt = dt
        if not self.committed_once:
            self.committed_dt = dt
            self.initial_dt = dt
        self.failed = False

    def steel(mut self, strain: Float64, explicit: Bool) -> Tuple[Float64, Float64]:
        var parameters = self.properties
        var old = self.steel_committed
        var t = old
        t.strain = strain
        t.stress = old.stress + parameters.modulus * (strain - old.strain)
        t.tangent = parameters.modulus
        t.flow = 0.0
        t.converged = True
        if explicit:
            var factor = self.dt / self.committed_dt if self.committed_dt > 0.0 else 1.0
            var increment = factor * (old.plastic_multiplier - self.previous_multiplier)
            t.flow = self.flow
            t.plastic_multiplier += increment
            if t.flow > 0.0:
                t.tensile_plastic += t.flow * increment
            t.stress -= t.flow * increment * parameters.modulus
            t.backstress_first = _backstress(
                old.backstress_first,
                parameters.hardening_first,
                parameters.recovery_first,
                t.flow,
                increment,
            )
            t.backstress_second = _backstress(
                old.backstress_second,
                parameters.hardening_second,
                parameters.recovery_second,
                t.flow,
                increment,
            )
        else:
            var relative = t.stress - t.backstress_first - t.backstress_second
            var residual = abs(relative) - parameters.yield_stress
            if residual > 0.0:
                t.converged = False
                var cumulative = 0.0
                for _ in range(1000):
                    var direction = _sign(relative)
                    var df = (
                        parameters.hardening_first * direction
                        - parameters.recovery_first * t.backstress_first
                    )
                    var ds = (
                        parameters.hardening_second * direction
                        - parameters.recovery_second * t.backstress_second
                    )
                    var derivative = direction * (-parameters.modulus * direction - df - ds)
                    if derivative == 0.0:
                        break
                    var increment = -residual / derivative
                    cumulative += increment
                    t.stress -= direction * increment * parameters.modulus
                    t.backstress_first = _backstress(
                        old.backstress_first,
                        parameters.hardening_first,
                        parameters.recovery_first,
                        direction,
                        cumulative,
                    )
                    t.backstress_second = _backstress(
                        old.backstress_second,
                        parameters.hardening_second,
                        parameters.recovery_second,
                        direction,
                        cumulative,
                    )
                    relative = t.stress - t.backstress_first - t.backstress_second
                    residual = abs(relative) - parameters.yield_stress
                    if abs(residual) < 1e-6 * parameters.yield_stress and abs(increment) < 1e-8:
                        t.converged = True
                        t.flow = _sign(relative)
                        t.plastic_multiplier += cumulative
                        if t.flow > 0.0:
                            t.tensile_plastic += t.flow * cumulative
                        var plastic_stiffness = parameters.recovery_first * (
                            parameters.hardening_first / parameters.recovery_first
                            - t.flow * t.backstress_first
                        ) + parameters.recovery_second * (
                            parameters.hardening_second / parameters.recovery_second
                            - t.flow * t.backstress_second
                        )
                        t.tangent = (
                            parameters.blend
                            * (
                                parameters.modulus
                                * plastic_stiffness
                                / (parameters.modulus + plastic_stiffness)
                            )
                            + (1.0 - parameters.blend) * parameters.modulus
                        )
                        break
            if parameters.implex:
                self.flow = t.flow
        self.steel_trial = t
        return (t.stress, t.tangent)

    def finish_trial(mut self, stress: Float64, tangent: Float64):
        var p = self.properties
        self.fracture_damage = 0.0
        if p.fracture:
            var initiation = p.ultimate_strain - p.yield_stress / p.modulus
            var plastic = self.steel_trial.tensile_plastic
            if plastic > initiation:
                var maximum = initiation + (
                    initiation
                    * 16.0
                    * p.radius
                    / self.element_length if p.regularize else initiation
                )
                var energy = (maximum - initiation) * p.yield_stress / 4.0
                var strength = max(
                    1.0e-4 * p.yield_stress,
                    p.yield_stress * exp(-p.yield_stress * (plastic - initiation) / energy),
                )
                self.fracture_damage = 1.0 - strength / p.yield_stress
        var factor = 1.0 - self.fracture_damage
        self.stress = stress * factor
        self.tangent = tangent * factor

    def evaluate(mut self, strain: Float64, dt: Float64):
        self.begin_trial(strain, dt)
        var mode = self.properties.implex
        if mode and self.properties.control:
            var implicit = self.steel(strain, False)
            var explicit = self.steel(strain, True)
            self.error = abs(explicit[0] - implicit[0]) / self.properties.yield_stress
            self.finish_trial(explicit[0], explicit[1])
        else:
            var response = self.steel(strain, mode)
            self.failed = not self.steel_trial.converged
            self.finish_trial(response[0], response[1])

    def needs_step_reduction(self) -> Bool:
        return self.failed or (
            self.properties.implex
            and self.properties.control
            and self.error > self.properties.tolerance
            and self.dt >= self.properties.minimum_step * self.initial_dt
        )

    def commit_response(mut self):
        self.energy += (
            0.5 * (self.committed_stress + self.stress) * (self.strain - self.committed_strain)
        )
        self.previous_multiplier = self.steel_committed.plastic_multiplier
        self.steel_committed = self.steel_trial
        self.committed_strain = self.strain
        self.committed_stress = self.stress
        self.committed_dt = self.dt
        self.committed_once = True

    def commit(mut self):
        if self.properties.implex:
            var implicit = self.steel(self.strain, False)
            self.error = abs(self.stress - implicit[0]) / self.properties.yield_stress
        self.commit_response()

    def revert(mut self):
        self.steel_trial = self.steel_committed
        self.strain = self.committed_strain
        self.stress = self.committed_stress
        self.dt = self.committed_dt
        self.failed = False
