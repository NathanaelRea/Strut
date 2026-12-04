from materials.uniaxial.backbone import BackboneKind, backbone_response
from materials.uniaxial.oo_hysteretic_rules import OORuleDef, OORuleState, OORuleFamily

comptime _EPS = 2.220446049250313e-16


struct _Envelope(Copyable, Movable):
    var kind: Int
    var parameters: List[Float64]
    var initial_stiffness: Float64
    var yield_strain: Float64

    def __init__(out self, encoded: List[Float64], start: Int, count: Int):
        self.kind = Int(encoded[start])
        self.parameters = []
        for i in range(count):
            self.parameters.append(encoded[start + 2 + i])
        self.initial_stiffness = backbone_response(self.kind, self.parameters, 0.0)[1]
        if self.kind == BackboneKind.Multilinear:
            self.yield_strain = self.parameters[0]
        elif self.kind == BackboneKind.Arctangent:
            self.yield_strain = abs(self.parameters[1] / self.parameters[0]) if count == 2 else abs(
                self.parameters[1]
            )
        elif self.kind == BackboneKind.Mander:
            self.yield_strain = abs(self.parameters[1])
        elif self.kind == BackboneKind.Raynor:
            self.yield_strain = self.parameters[1] / self.parameters[0]
        else:
            self.yield_strain = 0.0

    def response(self, strain: Float64) -> Tuple[Float64, Float64]:
        return backbone_response(self.kind, self.parameters, strain)


@fieldwise_init
struct _Point(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64
    var tangent: Float64


struct _Step(Copyable, Movable):
    var point: _Point
    var maximum: List[Float64]
    var target: List[Float64]
    var zero: List[Float64]
    var direction: Int
    var energy: Float64

    def __init__(out self, stiffness: Float64):
        self.point = _Point(0.0, 0.0, stiffness)
        self.maximum = [0.0, 0.0]
        self.target = [0.0, 0.0]
        self.zero = [0.0, 0.0]
        self.direction = -1
        self.energy = 0.0


struct OOHystereticHistory(Copyable, Movable):
    var envelopes: List[_Envelope]
    var unloading: List[OORuleState]
    var stiffness: List[OORuleState]
    var strength: List[OORuleState]
    var pinch_strain: Float64
    var pinch_force: Float64
    var trial: _Step
    var committed: _Step

    def __init__(out self, values: List[Float64], pinch_strain: Float64, pinch_force: Float64):
        self.envelopes = []
        self.unloading = []
        self.stiffness = []
        self.strength = []
        self.pinch_strain = pinch_strain
        self.pinch_force = pinch_force
        var index = 0
        for i in range(2):
            var count = Int(values[index + 1])
            self.envelopes.append(_Envelope(values, index, count))
            index += count + 2
            var unload = _decode_rule(values, index)
            var stiffness = _decode_rule(values, index + 5)
            var strength = _decode_rule(values, index + 10)
            self.unloading.append(OORuleState(unload, OORuleFamily.Unloading, i == 1))
            self.stiffness.append(OORuleState(stiffness, OORuleFamily.Stiffness, i == 1))
            self.strength.append(OORuleState(strength, OORuleFamily.Strength, i == 1))
            index += 15
        self.trial = _Step(self.envelopes[0].initial_stiffness)
        self.committed = self.trial.copy()

    def commit(mut self):
        self.committed = self.trial.copy()
        for i in range(2):
            self.unloading[i].commit()
            self.stiffness[i].commit()
            self.strength[i].commit()

    def revert(mut self):
        var tangent = self.trial.point.tangent
        self.trial = self.committed.copy()
        self.trial.point.tangent = tangent
        for i in range(2):
            self.unloading[i].revert()
            self.stiffness[i].revert()
            self.strength[i].revert()

    def evaluate(mut self, strain: Float64) -> Tuple[Float64, Float64]:
        var old_response = self.trial.point
        var t = self.committed.copy()
        var last = self.committed.point
        var delta = strain - last.strain
        t.point = _Point(strain, old_response.stress, old_response.tangent)
        if t.direction < 0:
            t.direction = 1 if delta < 0.0 else 0
        var side = 1 if strain < 0.0 else 0
        if abs(strain) > t.target[side]:
            t.maximum[side] = abs(strain)
            t.target[side] = abs(strain)
            var scale = self.strength[side].value()
            var value = self.envelopes[side].response(abs(strain))
            t.point.stress = scale * (-value[0] if side == 1 else value[0])
            t.point.tangent = scale * value[1]
            t.energy += 0.5 * (last.stress + t.point.stress) * delta
        elif abs(delta) > _EPS:
            var next_side = 1 if delta < 0.0 else 0
            self.increment(t, next_side, delta)
        self.trial = t^
        return (self.trial.point.stress, self.trial.point.tangent)

    def increment(mut self, mut t: _Step, side: Int, delta: Float64):
        var opposite = 1 - side
        var direction = -1.0 if side == 1 else 1.0
        var last = self.committed.point
        var strain = direction * t.point.strain
        var dx = direction * delta
        var last_force = direction * last.stress
        var opposite_unload = self.unloading[opposite].value()
        _ = self.stiffness[side].value()
        var strength = self.strength[side].value()
        var opposite_initial = self.envelopes[opposite].initial_stiffness
        if t.direction != side:
            t.direction = side
            if last_force <= 0.0:
                var measure = 0.0
                var positive = last.strain / self.envelopes[0].yield_strain
                var negative = last.strain / -self.envelopes[1].yield_strain
                self.unloading[opposite].set_measure(measure, positive, negative, t.energy)
                self.stiffness[side].set_measure(measure, positive, negative, t.energy)
                self.strength[side].set_measure(measure, positive, negative, t.energy)
                opposite_unload = self.unloading[opposite].value()
                var target_factor = self.stiffness[side].value()
                strength = self.strength[side].value()
                t.zero[opposite] = direction * last.strain - last_force / (
                    opposite_initial * opposite_unload
                )
                t.target[side] *= target_factor
        var unload = self.unloading[side].value()
        var envelope = self.envelopes[side].yield_strain
        if t.maximum[side] < envelope:
            t.maximum[side] = envelope
            t.target[side] = envelope
        var force = strength * self.envelopes[side].response(t.target[side])[0]
        var opposite_response = self.envelopes[opposite].response(self.committed.maximum[opposite])
        var limit = -1e16
        if opposite_response[1] < 0.0:
            limit = -self.committed.maximum[opposite] + opposite_response[0] / opposite_response[1]
        if limit > -1e16 and self.envelopes[opposite].response(-limit)[0] > 0.0:
            limit = -1e16
        var release = max(limit, t.zero[opposite])
        var reload_slope = unload * self.envelopes[side].initial_stiffness
        var opposite_slope = opposite_initial * opposite_unload
        var first = release + self.pinch_force * (t.target[side] - release)
        var second = t.target[side] - (1.0 - self.pinch_force) * force / reload_slope
        var change = first + (second - first) * self.pinch_strain
        var trial_force: Float64
        var tangent: Float64
        if strain < t.zero[opposite]:
            tangent = opposite_slope
            trial_force = last_force + tangent * dx
            if trial_force >= 0.0:
                trial_force = 0.0
                tangent = 0.0
        elif strain >= t.zero[opposite] and strain < change:
            if strain <= release:
                trial_force = 0.0
                tangent = 0.0
            else:
                tangent = force * self.pinch_force / (change - release)
                trial_force = (strain - release) * tangent
                var elastic = last_force + opposite_slope * dx
                if elastic < trial_force:
                    trial_force = elastic
                    tangent = opposite_slope
        else:
            tangent = (1.0 - self.pinch_force) * force / (t.target[side] - change)
            trial_force = self.pinch_force * force + (strain - change) * tangent
            var elastic = last_force + reload_slope * dx
            if elastic < trial_force:
                trial_force = elastic
                tangent = reload_slope
        t.point.stress = direction * trial_force
        t.point.tangent = tangent
        if t.direction != self.committed.direction:
            t.energy = 0.0
        else:
            t.energy += 0.5 * (last.stress + t.point.stress) * delta


def _decode_rule(values: List[Float64], index: Int) -> OORuleDef:
    return OORuleDef(
        Int(values[index]),
        values[index + 1],
        values[index + 2],
        values[index + 3],
        values[index + 4],
    )
