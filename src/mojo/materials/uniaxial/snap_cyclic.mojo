from std.ffi import external_call
from std.math import nan
from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from materials.uniaxial.snap_damage import SnapDamageHistory


comptime CLOUGH = 0
comptime CLOUGH_HENRY = 1
comptime CLOUGH_DAMAGE = 2
comptime PINCHING = 3
comptime PINCHING_DAMAGE = 4
comptime SMALL_DISPLACEMENT = 1.0e-10


def snap_cyclic_mode(name: String) -> Int:
    if name == "Clough" or name == "clough":
        return CLOUGH
    if name == "CloughHenry":
        return CLOUGH_HENRY
    if name == "CloughDamage" or name == "Clough_Damage":
        return CLOUGH_DAMAGE
    if name == "Pinching" or name == "pinching":
        return PINCHING
    if name in ["Pinching_Damage", "pinching_Damage", "PinchingDamage", "pinchingDamage"]:
        return PINCHING_DAMAGE
    return -1


def snap_cyclic_numeric_count(mode: Int) -> Int:
    if mode == CLOUGH_DAMAGE:
        return 8
    if mode == PINCHING_DAMAGE:
        return 11
    return 19 if mode == PINCHING else 16


def snap_cyclic_linked_damage(mode: Int) -> Bool:
    return mode == CLOUGH_DAMAGE or mode == PINCHING_DAMAGE


def _pow(base: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](base, exponent)


struct SnapCyclicSide(ImplicitlyCopyable):
    var intercept: Float64
    var peak_displacement: Float64
    var degraded_displacement: Float64
    var peak_force: Float64
    var yield_force: Float64
    var cap: Float64
    var last_displacement: Float64
    var last_force: Float64
    var hardening_ratio: Float64
    var cap_reference: Float64

    def __init__(
        out self,
        modulus: Float64,
        yield_force: Float64,
        hardening_ratio: Float64,
        cap: Float64,
        cap_slope: Float64,
    ):
        self.intercept = 0.0
        self.peak_displacement = yield_force / modulus
        self.degraded_displacement = self.peak_displacement
        self.peak_force = yield_force
        self.yield_force = yield_force
        self.cap = cap
        self.last_displacement = 0.0
        self.last_force = 0.0
        self.hardening_ratio = hardening_ratio
        var cap_force = yield_force + modulus * hardening_ratio * (cap - self.peak_displacement)
        self.cap_reference = -cap_slope * modulus * cap + cap_force


struct SnapCyclicStep(ImplicitlyCopyable):
    var displacement: Float64
    var force: Float64
    var tangent: Float64
    var unloading: Float64
    var excursion_stiffness: Float64
    var total_energy: Float64
    var excursion_energy: Float64
    var direction: Int
    var positive: SnapCyclicSide
    var negative: SnapCyclicSide

    def __init__(out self, p: List[Float64]):
        self.displacement = 0.0
        self.force = 0.0
        self.tangent = p[0]
        self.unloading = p[0]
        self.excursion_stiffness = p[0]
        self.total_energy = 0.0
        self.excursion_energy = 0.0
        self.direction = 0
        self.positive = SnapCyclicSide(p[0], p[1], p[3], p[6], p[5])
        self.negative = SnapCyclicSide(p[0], p[2], p[3], p[7], p[5])


struct SnapCyclicHistory(Copyable, Movable):
    var mode: Int
    var committed: SnapCyclicStep
    var trial: SnapCyclicStep
    var previous: SnapCyclicStep
    var damage: SnapDamageHistory

    def __init__(out self, definition: UniMaterialDefinition):
        self.mode = Int(definition.p1)
        ref p = definition.parameters.value()[]
        self.committed = SnapCyclicStep(p)
        self.trial = self.committed
        self.previous = self.committed
        var count = 4 if snap_cyclic_linked_damage(self.mode) else 0
        self.damage = SnapDamageHistory(p, snap_cyclic_numeric_count(self.mode), count)

    def commit(mut self):
        self.previous = self.committed
        self.committed = self.trial
        if snap_cyclic_linked_damage(self.mode):
            for index in [1, 0, 2, 3]:
                self.damage.commit(
                    index,
                    self.trial.displacement,
                    self.trial.force,
                    self.trial.unloading if index == 1 else 0.0,
                )

    def revert(mut self):
        self.trial = self.committed
        if self.mode >= CLOUGH_DAMAGE:
            self.committed = self.previous
            self.damage.revert()

    def response(self, step: SnapCyclicStep) -> Tuple[Float64, Float64]:
        if self.mode == CLOUGH_HENRY and not (step.force < 0.0):
            return (0.0, 0.0)
        return (step.force, step.tangent)


def _envelope(
    side: SnapCyclicSide,
    direction: Float64,
    strain: Float64,
    modulus: Float64,
    original_yield: Float64,
    residual_factor: Float64,
    cap_slope: Float64,
) -> Tuple[Float64, Float64]:
    if direction * strain < 0.0:
        return (0.0, 0.0)
    var yield_displacement = side.yield_force / modulus
    var cap_force = modulus * side.cap
    var residual = residual_factor * cap_force
    if direction * yield_displacement < direction * side.cap:
        var hardening = modulus * side.hardening_ratio
        cap_force = side.yield_force + side.hardening_ratio * modulus * (
            side.cap - yield_displacement
        )
        residual = residual_factor * original_yield
        if direction * strain <= direction * yield_displacement:
            return (modulus * strain, modulus)
        if direction * strain <= direction * side.cap:
            return (side.yield_force + hardening * (strain - yield_displacement), hardening)
    elif direction * strain <= direction * side.cap:
        return (modulus * strain, modulus)
    var softening = cap_slope * modulus
    var residual_start = side.cap + (residual - cap_force) / softening
    if direction * strain <= direction * residual_start:
        return (cap_force + softening * (strain - side.cap), softening)
    return (residual + strain * 0.0, 0.0)


def _reload_clough(
    side: SnapCyclicSide, direction: Float64, strain: Float64, peak_force: Float64
) -> Tuple[Float64, Float64]:
    var intercept = side.intercept
    var peak = side.peak_displacement
    var stiffness = peak_force / (peak - intercept)
    var target = side.last_displacement
    var target_force = side.last_force
    if direction * target > direction * intercept and direction * target < direction * peak:
        var previous_slope = target_force / (target - intercept)
        if previous_slope > stiffness and direction * target_force < direction * peak_force:
            if direction * strain < direction * target:
                return (previous_slope * (strain - intercept), previous_slope)
            var reloading_slope = (peak_force - target_force) / (peak - target)
            return (target_force + reloading_slope * (strain - target), reloading_slope)
    return (stiffness * (strain - intercept), stiffness)


def _reload_pinching(
    side: SnapCyclicSide,
    direction: Float64,
    strain: Float64,
    peak_force: Float64,
    peak: Float64,
    unloading: Float64,
    pinching_force: Float64,
    pinching_displacement: Float64,
) -> Tuple[Float64, Float64]:
    var intercept = side.intercept
    var pinch_displacement = pinching_displacement * (peak - peak_force / unloading)
    if direction * intercept <= direction * pinch_displacement:
        var pinch_slope = peak_force * pinching_force / (peak - intercept)
        if direction * strain < direction * pinch_displacement:
            return (pinch_slope * (strain - intercept), pinch_slope)
        var force_at_pinch = pinch_slope * (pinch_displacement - intercept)
        var reloading_slope = (peak_force - force_at_pinch) / (peak - pinch_displacement)
        return (force_at_pinch + reloading_slope * (strain - pinch_displacement), reloading_slope)
    if direction * intercept > direction * pinch_displacement:
        var reloading_slope = peak_force / (peak - intercept)
        return (reloading_slope * (strain - intercept), reloading_slope)
    return (nan[DType.float64](), nan[DType.float64]())


def _energy_damage(
    p: List[Float64], column: Int, start: Int, initial_energy: Float64, step: SnapCyclicStep
) -> Float64:
    var capacity = p[start + column]
    if capacity == 0.0:
        return 0.0
    return _pow(
        step.excursion_energy / (initial_energy * capacity - step.total_energy),
        p[start + 4 + column],
    )


def snap_cyclic_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    ref history = state.snap_cyclic[0]
    ref p = definition.parameters.value()[]
    var mode = history.mode
    var pinching = mode >= PINCHING
    var linked = snap_cyclic_linked_damage(mode)
    var modulus = p[0]
    var cap_slope = p[5]
    var residual_factor = p[4]
    var step = history.committed
    var increment = strain - step.displacement
    var positive = increment >= 0.0
    var sign = 1.0 if positive else -1.0
    var direction = 1 if positive else 2
    var active = step.positive if positive else step.negative
    var opposite = step.negative if positive else step.positive
    var initial_yield_force = p[1] if positive else p[2]
    var initial_yield = initial_yield_force / modulus
    var peak = active.degraded_displacement if mode == PINCHING_DAMAGE else active.peak_displacement
    var opposite_peak = (
        opposite.degraded_displacement if mode == PINCHING_DAMAGE else opposite.peak_displacement
    )
    var initial_energy = p[1] * (p[1] / modulus)
    var capacities = 11 if pinching else 8
    var reversing = step.direction != 0 and step.direction != direction
    step.direction = direction
    if reversing:
        var degradable = history.damage.has(1) if linked else p[capacities + 1] != 0.0
        if degradable:
            var stiffness_ratio: Float64
            if linked:
                stiffness_ratio = history.damage.response(1)
                if stiffness_ratio >= 1.0:
                    stiffness_ratio = 1.0
            else:
                var stiffness_energy = initial_energy * p[capacities + 1]
                var recoverable = 0.5 * step.force * step.force / step.unloading
                var numerator = step.excursion_energy - recoverable
                var denominator = stiffness_energy - (step.total_energy - recoverable)
                if pinching:
                    if numerator / denominator < 0.0:
                        recoverable = 0.0
                elif numerator <= 0.0 or denominator < 0.0:
                    recoverable = 0.0
                stiffness_ratio = _pow(
                    (step.excursion_energy - recoverable)
                    / (stiffness_energy - (step.total_energy - recoverable)),
                    p[capacities + 5],
                )
            var base = modulus if mode == PINCHING_DAMAGE else step.excursion_stiffness
            step.unloading = base * (1.0 - stiffness_ratio)
            if pinching:
                var lower_bound = (active.peak_force - opposite.peak_force) / (peak - opposite_peak)
                if step.unloading <= lower_bound:
                    step.unloading = lower_bound
        if pinching and not positive and step.unloading <= 1.0e-7:
            return
        if sign * step.force < 0.0:
            active.intercept = step.displacement - step.force / step.unloading
            if (
                abs(peak - initial_yield) >= SMALL_DISPLACEMENT
                and abs(active.intercept) <= SMALL_DISPLACEMENT
            ):
                active.intercept = 1.0e-9
        if abs(opposite_peak - step.displacement) <= SMALL_DISPLACEMENT:
            opposite.intercept = active.intercept + sign * SMALL_DISPLACEMENT

    var force: Float64
    var tangent: Float64
    if sign * strain >= sign * peak if positive or not pinching else strain < peak:
        force, tangent = _envelope(
            active, sign, strain, modulus, initial_yield_force, residual_factor, cap_slope
        )
        active.peak_displacement = strain
        active.degraded_displacement = strain
        active.peak_force = force
        if not pinching:
            active.last_displacement = strain + sign * SMALL_DISPLACEMENT
            active.last_force = force
    elif abs(active.intercept) > SMALL_DISPLACEMENT:
        var peak_force, _ = _envelope(
            active, sign, peak, modulus, initial_yield_force, residual_factor, cap_slope
        )
        if pinching:
            active.peak_force = peak_force
        var linear_force = step.force + step.unloading * increment
        if (
            sign * strain
            < sign * active.intercept if pinching else sign * strain
            <= sign * active.intercept
        ):
            force = linear_force
            tangent = step.unloading
            if (
                not pinching
                and reversing
                and abs(tangent - step.tangent) > SMALL_DISPLACEMENT
                and step.displacement != opposite_peak
            ):
                opposite.last_displacement = step.displacement
                opposite.last_force = step.force
        else:
            var reloading_force: Float64
            if pinching:
                reloading_force, tangent = _reload_pinching(
                    active,
                    sign,
                    strain,
                    peak_force,
                    peak,
                    step.unloading,
                    p[8] if positive else p[9],
                    p[10],
                )
            else:
                reloading_force, tangent = _reload_clough(active, sign, strain, peak_force)
            force = (
                linear_force if sign * linear_force < sign * reloading_force else reloading_force
            )
            if abs(force - linear_force) < SMALL_DISPLACEMENT:
                tangent = step.unloading
    elif strain > 0.0:
        var tension = active if positive else opposite
        force, tangent = _envelope(tension, 1.0, strain, modulus, p[1], residual_factor, cap_slope)
    else:
        var compression = opposite if positive else active
        force, tangent = _envelope(
            compression, -1.0, strain, modulus, p[2], residual_factor, cap_slope
        )

    if linked:
        if history.damage.has(1):
            _ = history.damage.response(1 if pinching else 0)
        for index in [0, 2, 3]:
            _ = history.damage.response(index)
    else:
        var increment_energy = 0.5 * (force + step.force) * increment
        step.total_energy += increment_energy
        step.excursion_energy += increment_energy

    var positive_peak = active.peak_displacement if positive else opposite.peak_displacement
    var negative_peak = opposite.peak_displacement if positive else active.peak_displacement
    if mode == PINCHING_DAMAGE:
        positive_peak = active.degraded_displacement if positive else opposite.degraded_displacement
        negative_peak = opposite.degraded_displacement if positive else active.degraded_displacement
    if force * step.force < 0.0 and (
        (step.force > 0.0 and positive_peak > p[1] / modulus)
        or (step.force < 0.0 and negative_peak < p[2] / modulus)
    ):
        var strength: Float64
        var accelerated: Float64
        var capping: Float64
        if linked:
            var damage_direction = (1 if positive else -1) if pinching else 0
            strength = history.damage.response(0, damage_direction)
            accelerated = history.damage.response(2, damage_direction)
            capping = history.damage.response(3, damage_direction)
        else:
            strength = _energy_damage(p, 0, capacities, initial_energy, step)
            accelerated = _energy_damage(p, 2, capacities, initial_energy, step)
            capping = _energy_damage(p, 3, capacities, initial_energy, step)
        if mode != PINCHING:
            if strength >= 1.0:
                strength = 1.0
            if accelerated >= 1.0:
                accelerated = 1.0
            if capping >= 1.0:
                capping = 1.0
        step.excursion_stiffness = step.unloading
        step.excursion_energy = 0.0
        if mode == PINCHING_DAMAGE:
            var initial_cap = p[6] if positive else p[7]
            active.yield_force = initial_yield_force * (1.0 - strength)
            active.hardening_ratio = p[3] * (1.0 - strength)
            active.cap_reference = (
                -cap_slope * modulus * initial_cap
                + initial_yield_force
                + modulus * p[3] * (initial_cap - initial_yield)
            ) * (1.0 - capping)
            active.degraded_displacement = active.peak_displacement * (1.0 + accelerated)
        else:
            active.yield_force *= 1.0 - strength
            active.hardening_ratio *= 1.0 - strength
            active.cap_reference *= 1.0 - capping
            active.peak_displacement *= 1.0 + accelerated
        var hardening = active.hardening_ratio * modulus
        var first_cap = active.cap_reference / (modulus - cap_slope * modulus)
        var second_cap = (
            active.cap_reference + hardening * (active.yield_force / modulus) - active.yield_force
        ) / (hardening - cap_slope * modulus)
        active.cap = first_cap if sign * first_cap > sign * second_cap else second_cap
    step.displacement = strain
    step.force = force
    step.tangent = tangent
    if positive:
        step.positive = active
        step.negative = opposite
    else:
        step.negative = active
        step.positive = opposite
    history.trial = step
    state.eps_t = strain
    state.sig_t, state.tangent_t = history.response(step)
