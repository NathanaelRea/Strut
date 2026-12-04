from std.math import pow


@fieldwise_init
struct Joint2DDamageDef(Copyable, Movable):
    var model: String
    var measure: String
    var parameters: List[Float64]


struct Joint2DDamage(Copyable, Movable):
    var definition: Optional[Joint2DDamageDef]
    var damage_value: Float64
    var displacement: Float64
    var force: Float64
    var total_energy: Float64
    var excursion_energy: Float64
    var excursion_damage: Float64
    var cycle_damage: Float64
    var latest_recorded_damage: Float64
    var peak: Float64
    var plastic_displacement: Float64
    var deferred_increment: Float64
    var positive_cycle: Float64
    var negative_cycle: Float64
    var positive_peak: Float64
    var negative_peak: Float64
    var positive_half_cycles: Float64
    var negative_half_cycles: Float64

    def __init__(out self, definition: Optional[Joint2DDamageDef] = None):
        self.definition = definition.copy()
        self.damage_value = 0.0
        self.displacement = 0.0
        self.force = 0.0
        self.total_energy = 0.0
        self.excursion_energy = 0.0
        self.excursion_damage = 0.0
        self.cycle_damage = 0.0
        self.latest_recorded_damage = 0.0
        self.peak = 0.0
        self.plastic_displacement = 0.0
        self.deferred_increment = 0.0
        self.positive_cycle = 0.0
        self.negative_cycle = 0.0
        self.positive_peak = 0.0
        self.negative_peak = 0.0
        self.positive_half_cycles = 0.0
        self.negative_half_cycles = 0.0

    def commit(mut self, displacement: Float64, force: Float64, stiffness: Float64):
        if not self.definition:
            return
        ref definition = self.definition.value()
        ref args = definition.parameters
        var work = 0.5 * (force + self.force) * (displacement - self.displacement)
        var elastic_energy = 0.5 * force * force / stiffness if stiffness != 0.0 else 0.0
        if definition.model == "NormalizedPeak":
            var measure = displacement
            if definition.measure == "force":
                measure = force
            elif definition.measure == "plastic":
                if stiffness != 0.0:
                    measure -= force / stiffness
            elif definition.measure == "energy":
                measure = self.total_energy + work
            var value = measure / args[0] if measure >= 0.0 else abs(measure / args[1])
            if abs(value) >= self.damage_value:
                self.damage_value = value
        elif definition.model == "Kratzig":
            self.advance_kratzig(displacement, force, args[0], args[1])
        elif definition.model == "ParkAng":
            if stiffness < 0.0:
                return
            self.peak = max(abs(displacement), self.peak)
            var plastic_energy = self.total_energy + work - elastic_energy
            self.damage_value = max(
                self.damage_value,
                self.peak / args[0] + args[1] * plastic_energy / args[2] / args[0],
            )
        elif definition.model == "Mehanny":
            var plastic = displacement - force / stiffness if stiffness != 0.0 else displacement
            self.advance_mehanny(plastic, args[5], args[6])
        elif definition.model == "HystereticEnergy":
            if stiffness < 0.0:
                return
            var total_energy = self.total_energy + work
            var excursion_energy = self.excursion_energy + work
            if force == 0.0:
                self.cycle_damage += (1.0 - self.cycle_damage) * self.excursion_damage
                excursion_energy = 0.0
                total_energy = self.total_energy
            elif self.force * force < 0.0:
                var zero_disp = 0.5 * (displacement + self.displacement)
                if abs(self.force + force) >= 1.0e-6:
                    zero_disp = (self.force * displacement + force * self.displacement) / (
                        self.force + force
                    )
                var old_work = 0.5 * self.force * (zero_disp - self.displacement)
                var excursion = pow(
                    (self.excursion_energy + old_work) / (args[0] - self.total_energy - old_work),
                    args[1],
                )
                self.cycle_damage += (1.0 - self.cycle_damage) * excursion
                excursion_energy = 0.5 * force * (displacement - zero_disp)
                total_energy = self.total_energy + excursion_energy
            if excursion_energy - elastic_energy < 0.0 or total_energy - elastic_energy < 0.0:
                elastic_energy = 0.0
            self.excursion_damage = pow(
                (excursion_energy - elastic_energy)
                / ((args[0] - elastic_energy) - (total_energy - elastic_energy)),
                args[1],
            )
            self.excursion_energy = excursion_energy
            self.total_energy = total_energy
            self.latest_recorded_damage = self.damage_value
        if definition.model != "HystereticEnergy":
            self.total_energy += work
        self.force = force
        self.displacement = displacement

    def advance_mehanny(mut self, plastic: Float64, absolute_tol: Float64, relative_scale: Float64):
        var increment = plastic - self.plastic_displacement
        self.plastic_displacement = plastic
        if increment == 0.0:
            return
        var prev_positive = self.positive_cycle
        var prev_negative = self.negative_cycle
        var combined = increment + self.deferred_increment
        var relative_tol = relative_scale * self.positive_peak
        if (
            (increment >= absolute_tol and increment >= relative_tol)
            or (combined >= absolute_tol and combined >= relative_tol)
            or (increment <= -absolute_tol and increment >= -relative_tol)
            or (combined <= -absolute_tol and combined <= -relative_tol)
        ):
            if prev_positive == 0.0 and prev_negative == 0.0:
                self.positive_cycle = max(increment, 0.0)
                self.negative_cycle = min(increment, 0.0)
            elif prev_positive > 0.0:
                if combined >= 0.0:
                    self.positive_cycle = prev_positive + increment + self.deferred_increment
                else:
                    self.positive_cycle = 0.0
                    self.negative_cycle = combined
            elif combined <= 0.0:
                self.negative_cycle = prev_negative + increment + self.deferred_increment
            else:
                self.negative_cycle = 0.0
                self.positive_cycle = combined
            self.deferred_increment = 0.0
        else:
            self.deferred_increment = combined
        if self.positive_cycle > 0.0 and self.negative_cycle == 0.0:
            if self.positive_cycle > self.positive_peak:
                self.positive_peak = self.positive_cycle
            else:
                self.positive_half_cycles += self.positive_cycle - prev_positive
        elif self.positive_cycle == 0.0 and self.negative_cycle < 0.0:
            if self.negative_cycle < self.negative_peak:
                self.negative_peak = self.negative_cycle
            else:
                self.negative_half_cycles += self.negative_cycle - prev_negative

    def trial_damage(mut self) -> Float64:
        if self.definition and self.definition.value().model == "HystereticEnergy":
            self.damage_value = max(
                self.latest_recorded_damage,
                self.cycle_damage
                + self.excursion_damage
                - self.excursion_damage * self.cycle_damage,
            )
        if self.definition and self.definition.value().model == "Mehanny":
            ref args = self.definition.value().parameters
            var positive = pow(self.positive_half_cycles, args[1])
            var negative = pow(abs(self.negative_half_cycles), args[1])
            var pos_damage = (pow(self.positive_peak, args[0]) + positive) / (
                pow(args[3], args[0]) + positive
            )
            var neg_damage = (pow(abs(self.negative_peak), args[0]) + negative) / (
                pow(abs(args[4]), args[0]) + negative
            )
            return pow(pow(pos_damage, args[2]) + pow(neg_damage, args[2]), 1.0 / args[2])
        return self.damage_value

    def directional_damage(mut self, direction: Int) -> Float64:
        if not self.definition:
            return 0.0
        ref definition = self.definition.value()
        ref args = definition.parameters
        if definition.model == "Mehanny" and direction != 0:
            var positive = pow(self.positive_half_cycles, args[1])
            var negative = pow(abs(self.negative_half_cycles), args[1])
            var pos_damage = (pow(self.positive_peak, args[0]) + positive) / (
                pow(args[3], args[0]) + positive
            )
            var neg_damage = (pow(abs(self.negative_peak), args[0]) + negative) / (
                pow(abs(args[4]), args[0]) + negative
            )
            var pos_factor = args[7] if direction < 0 else 1.0
            var neg_factor = args[8] if direction > 0 else 1.0
            return pow(
                pos_factor * pow(pos_damage, args[2]) + neg_factor * pow(neg_damage, args[2]),
                1.0 / args[2],
            )
        if definition.model == "Kratzig" and direction != 0:
            if direction > 0:
                return (self.positive_cycle + self.positive_half_cycles) / (
                    args[0] + self.positive_half_cycles
                )
            return (abs(self.negative_cycle) + abs(self.negative_half_cycles)) / (
                args[1] + abs(self.negative_half_cycles)
            )
        return self.trial_damage()

    def advance_kratzig(
        mut self,
        displacement: Float64,
        force: Float64,
        positive_limit: Float64,
        negative_limit: Float64,
    ):
        var delta = displacement - self.displacement
        var crossing = (displacement > 0.0 and self.displacement < 0.0) or (
            displacement < 0.0 and self.displacement > 0.0
        )
        if crossing:
            var zero_force = 0.5 * (force + self.force)
            if abs(delta) > 1.0e-6:
                zero_force = self.force - (force - self.force) * self.displacement / delta
            var previous_work = 0.5 * (zero_force + self.force) * (0.0 - self.displacement)
            var next_work = 0.5 * (force + zero_force) * displacement
            if displacement > 0.0:
                self.negative_half_cycles += previous_work
                if displacement <= self.positive_peak:
                    self.positive_half_cycles += next_work
                else:
                    self.positive_peak = displacement
                    self.positive_half_cycles += 0.5 * (force + self.force) * delta
            else:
                self.positive_half_cycles += previous_work
                if displacement >= self.negative_peak:
                    self.negative_half_cycles += next_work
                else:
                    self.negative_peak = displacement
                    self.negative_half_cycles += 0.5 * (force + self.force) * delta
        elif displacement > 0.0:
            if displacement <= self.positive_peak:
                self.positive_half_cycles += 0.5 * (force + self.displacement) * delta
            else:
                var peak_force = (
                    self.force
                    + (force - self.force) * (self.positive_peak - self.displacement) / delta
                )
                self.positive_cycle += (
                    0.5 * (force + peak_force) * (displacement - self.positive_peak)
                )
                self.positive_half_cycles += (
                    0.5 * (peak_force + self.force) * (self.positive_peak - self.displacement)
                )
                self.positive_peak = displacement
        elif displacement < 0.0:
            if displacement >= self.negative_peak:
                self.negative_half_cycles += 0.5 * (force + self.displacement) * delta
            else:
                var peak_force = (
                    self.force
                    + (force - self.force) * (self.negative_peak - self.displacement) / delta
                )
                self.negative_cycle += (
                    0.5 * (force + peak_force) * (displacement - self.negative_peak)
                )
                self.negative_half_cycles += (
                    0.5 * (peak_force + self.force) * (self.negative_peak - self.displacement)
                )
                self.negative_peak = displacement
        elif self.displacement < 0.0:
            self.negative_half_cycles += 0.5 * (force + self.force) * delta
        elif self.displacement > 0.0:
            self.positive_half_cycles += 0.5 * (force + self.force) * delta
        var positive = (self.positive_cycle + self.positive_half_cycles) / (
            positive_limit + self.positive_half_cycles
        )
        var negative = (self.negative_cycle + self.negative_half_cycles) / (
            negative_limit + self.negative_half_cycles
        )
        var damage = positive + negative - positive * negative
        if damage >= self.damage_value:
            self.damage_value = damage
