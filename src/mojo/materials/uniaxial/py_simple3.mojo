from std.math import abs, log, sqrt


comptime _TOL: Float64 = 1.0e-12


def _sign(value: Float64) -> Float64:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


struct PySimple3Point(ImplicitlyCopyable, Movable):
    var pin_forward: Float64
    var pin_backward: Float64
    var pin: Float64
    var yield_direction: Float64
    var backstress: Float64
    var increment: Float64
    var elastic_increment: Float64
    var elastic_total: Float64
    var step: Float64
    var damping_tangent: Float64

    def __init__(out self):
        self.pin_forward = 0.0
        self.pin_backward = 0.0
        self.pin = 0.0
        self.yield_direction = 0.0
        self.backstress = 0.0
        self.increment = 0.0
        self.elastic_increment = 0.0
        self.elastic_total = 0.0
        self.step = 0.0
        self.damping_tangent = 0.0


@fieldwise_init
struct _ReturnMapping(ImplicitlyCopyable, Movable):
    var pult: Float64
    var pyield: Float64
    var stiffness: Float64
    var shape: Float64
    var dashpot: Float64
    var previous_force: Float64
    var previous_tangent: Float64
    var previous: PySimple3Point
    var trial: PySimple3Point
    var previous_step: Float64
    var predictor: Float64
    var predictor_tangent: Float64
    var origin: Float64
    var bump: Float64

    def residual(self, force: Float64) -> Float64:
        var direction = _sign(self.trial.increment)
        if not (self.pult > force * direction):
            return 0.0
        if self.trial.step == 0.0:
            return (
                (force - self.origin) * (1.0 - 1.0 / self.shape)
                + (self.trial.pin - self.pult * direction)
                * (log(self.pult - force * direction) - log(self.pult - self.origin * direction))
                / self.shape
                - self.stiffness * self.trial.increment
            )
        var predictor_direction = _sign(self.predictor - self.origin)
        return (
            self.shape
            * self.stiffness
            * (
                self.trial.increment
                - (
                    force
                    - self.origin
                    + (
                        self.dashpot * (self.previous.elastic_increment / self.previous_step)
                        - self.bump
                    )
                )
                / (self.stiffness + self.dashpot / self.trial.step)
            )
            + (force - self.origin)
            + (self.trial.pin - self.pult * predictor_direction)
            * (
                log(self.pult - self.origin * predictor_direction)
                - log(self.pult - force * predictor_direction)
            )
        )

    def update_elastic_displacement(mut self, force: Float64):
        # OpenSees evaluates this expression even when the static step is zero.
        self.trial.elastic_total = (
            force
            - self.origin
            + self.stiffness * self.previous.elastic_total
            + self.dashpot * self.previous.elastic_total / self.trial.step
            + self.dashpot * self.previous.elastic_increment / self.previous_step
        ) / (self.stiffness + self.dashpot / self.trial.step)
        self.trial.elastic_increment = self.trial.elastic_total - self.previous.elastic_total

    def damping(self, force: Float64) -> Float64:
        if self.trial.step == 0.0 or self.dashpot == 0.0:
            return 0.0
        if self.trial.increment == 0.0:
            return force - self.previous_force
        return self.dashpot * (self.trial.elastic_increment / self.trial.increment)

    def plastic_response(mut self, force: Float64, saturated: Bool = False) -> Float64:
        self.update_elastic_displacement(force)
        var direction = _sign(self.trial.increment)
        var force_direction = _sign(force - self.previous_force)
        var backstress_direction = direction
        if not saturated and force_direction != direction:
            backstress_direction = -direction
        self.trial.backstress = force - self.pyield * backstress_direction
        var elastic_tangent = self.stiffness
        var plastic_direction = direction
        if (
            self.trial.increment == 0.0
            and self.trial.elastic_increment != 0.0
            and self.dashpot != 0.0
        ):
            return self.previous_tangent
        if self.trial.increment != 0.0 and self.trial.elastic_increment != 0.0:
            elastic_tangent += self.dashpot * (
                1.0 / self.trial.step
                - self.previous.elastic_increment
                / (self.previous_step * self.trial.elastic_increment)
            )
            plastic_direction = force_direction
        var plastic_tangent = (
            self.shape
            * self.stiffness
            * ((force - self.pult * plastic_direction) / (self.trial.pin - force))
        )
        return 1.0 / (1.0 / elastic_tangent + 1.0 / plastic_tangent)

    def solve(mut self) -> Tuple[Float64, Float64]:
        var direction = _sign(self.trial.increment)
        var predictor_direction = _sign(self.predictor - self.previous_force)
        if (
            abs(self.previous_force) > 0.99 * self.pult
            and abs(self.predictor) > abs(self.pult)
            and (direction == _sign(self.previous.increment) or direction == 0.0)
        ):
            var force = (self.pult - _TOL) * direction
            if predictor_direction == 1.0:
                self.trial.pin = self.trial.pin_forward
            elif predictor_direction == -1.0:
                self.trial.pin = self.trial.pin_backward
            self.trial.yield_direction = predictor_direction
            return force, self.plastic_response(force, True)

        var lower = self.previous_force
        var upper: Float64
        if (
            predictor_direction != direction
            and predictor_direction != 0.0
            and predictor_direction != self.previous.yield_direction
        ):
            if self.trial.increment == 0.0:
                self.trial.pin = self.previous.backstress + self.pyield * predictor_direction
                self.trial.yield_direction = predictor_direction
                self.previous_step = self.trial.step
            else:
                self.trial.pin = self.previous.backstress - self.pyield * direction
                self.trial.yield_direction = -direction
            lower = self.trial.pin
            self.origin = lower
            self.bump = self.previous_force - lower
        else:
            if self.trial.yield_direction != direction and direction != 0.0:
                self.trial.pin = self.previous.backstress + self.pyield * direction
            if predictor_direction != 0.0:
                self.trial.yield_direction = predictor_direction
        upper = (1.0 - 0.5 * _TOL) * self.trial.yield_direction * self.pult

        if lower < self.trial.pin < upper or upper < self.trial.pin < lower:
            lower = self.trial.pin
            self.origin = lower
            self.bump = lower - self.previous_force
        if predictor_direction == 1.0:
            if self.previous.yield_direction != 0.0 and self.trial.pin >= self.previous.pin_forward:
                self.trial.pin = self.previous.pin_forward
            self.trial.pin_forward = self.trial.pin
        elif predictor_direction == -1.0:
            if (
                self.previous.yield_direction != 0.0
                and self.trial.pin <= self.previous.pin_backward
            ):
                self.trial.pin = self.previous.pin_backward
            self.trial.pin_backward = self.trial.pin
        else:
            self.trial.pin = self.previous.pin

        var tolerance = _TOL * self.pult
        var r_lower = self.residual(lower)
        var r_upper = self.residual(upper)
        if abs(r_lower) < tolerance:
            return lower, self.plastic_response(lower)
        if abs(r_upper) < tolerance:
            return upper, self.plastic_response(upper)
        if _sign(r_lower) == _sign(r_upper):
            upper = (1.0 - 1.0e-10 * _TOL) * self.trial.yield_direction * self.pult
            r_upper = self.residual(upper)
            if abs(r_upper) < tolerance:
                var force = (1.0 - 0.5 * _TOL) * self.trial.yield_direction * self.pult
                return force, self.plastic_response(force)

        for _ in range(200):
            if not (abs(r_lower) > tolerance and abs(r_upper) > tolerance):
                return self.predictor, self.predictor_tangent
            var mid = (lower + upper) / 2.0
            var r_mid = self.residual(mid)
            if abs(r_mid) < tolerance:
                return mid, self.plastic_response(mid)
            var next = mid + (mid - lower) * (
                (_sign(r_lower - r_upper) * r_mid) / sqrt(r_mid * r_mid - r_lower * r_upper)
            )
            var r_next = self.residual(next)
            if abs(r_next) < tolerance:
                return next, self.plastic_response(next)
            if _sign(r_mid) != _sign(r_next):
                lower = mid
                r_lower = r_mid
                upper = next
                r_upper = r_next
            elif _sign(r_lower) != _sign(r_next):
                upper = next
                r_upper = r_next
            elif _sign(r_upper) != _sign(r_next):
                lower = next
                r_lower = r_next

        if abs(lower) > 0.995 * self.pult and abs(upper) > 0.995 * self.pult:
            var force = (lower + upper) / 2.0
            if abs(force) >= self.pult:
                force = (self.pult - _TOL) * direction
            return force, self.plastic_response(force)
        self.trial.backstress = self.previous.backstress
        self.trial.elastic_increment = self.trial.increment
        return self.previous_force, self.previous_tangent


def py_simple3_response(
    pult: Float64,
    pyield: Float64,
    stiffness: Float64,
    shape: Float64,
    dashpot: Float64,
    mut committed: PySimple3Point,
    previous_trial: PySimple3Point,
    committed_strain: Float64,
    committed_force: Float64,
    committed_tangent: Float64,
    strain: Float64,
    rate: Float64,
    dt: Float64,
) -> Tuple[Float64, Float64, Float64, PySimple3Point]:
    var trial = committed
    trial.elastic_increment = previous_trial.elastic_increment
    trial.elastic_total = previous_trial.elastic_total
    trial.increment = strain - committed_strain
    if abs(trial.increment) <= 1.0e-10:
        trial.increment = 0.0
    trial.step = dt
    if committed.elastic_increment == 0.0:
        committed.step = dt
    var dy = trial.increment
    var direction = _sign(dy)
    var predictor = committed_force + stiffness * dy
    if rate != 0.0:
        predictor += (dashpot / dt) * dy
        predictor -= (dashpot / committed.step) * committed.elastic_increment
    if (
        direction != 0.0
        and direction != trial.yield_direction
        and _sign(predictor - committed_force) != direction
    ):
        predictor = committed_force + 1.0e-6 * direction
    var tangent = stiffness
    if rate != 0.0:
        if dy != 0.0 and dashpot != 0.0:
            tangent += dashpot * (1.0 / dt - committed.elastic_increment / (committed.step * dy))
        elif dy == 0.0 and dashpot != 0.0 and _sign(predictor - committed_force) != 0.0:
            tangent = committed_tangent
    var mapping = _ReturnMapping(
        pult,
        pyield,
        stiffness,
        shape,
        dashpot,
        committed_force,
        committed_tangent,
        committed,
        trial,
        committed.step,
        predictor,
        tangent,
        committed_force,
        0.0,
    )
    var force = predictor
    var yield_function = abs(predictor - committed.backstress) - pyield
    if yield_function <= 0.0:
        mapping.update_elastic_displacement(predictor)
    elif yield_function > 0.0:
        var response = mapping.solve()
        force = response[0]
        tangent = response[1]
    mapping.trial.damping_tangent = mapping.damping(force)
    return committed_strain if dy == 0.0 else strain, force, tangent, mapping.trial
