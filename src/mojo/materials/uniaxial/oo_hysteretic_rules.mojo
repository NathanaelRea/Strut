from std.math import pow


struct OORuleKind:
    comptime Constant = 1
    comptime Energy = 2
    comptime Ductility = 3
    comptime Takeda = 4
    comptime Karsan = 5
    comptime Pincheira = 6
    comptime ACI = 7
    comptime Petrangeli = 8


struct OORuleFamily:
    comptime Unloading = 0
    comptime Stiffness = 1
    comptime Strength = 2


@fieldwise_init
struct OORuleDef(ImplicitlyCopyable, Movable):
    var kind: Int
    var a: Float64
    var b: Float64
    var c: Float64
    var d: Float64

    def __init__(out self, kind: Int, values: List[Float64]):
        self.kind = kind
        self.a = values[0]
        self.b = values[1]
        self.c = values[2] if len(values) > 2 else 0.0
        self.d = values[3] if len(values) > 3 else 0.0

    def parameters(self) -> List[Float64]:
        return [Float64(self.kind), self.a, self.b, self.c, self.d]


struct OORuleState(ImplicitlyCopyable, Movable):
    var definition: OORuleDef
    var family: Int
    var negative: Bool
    var measure: Float64
    var committed_measure: Float64
    var value_t: Float64
    var value_c: Float64
    var energy_t: Float64
    var energy_c: Float64
    var maximum_t: Float64
    var maximum_c: Float64
    var cycles_t: Int
    var cycles_c: Int

    def __init__(out self, definition: OORuleDef, family: Int, negative: Bool):
        self.definition = definition
        self.family = family
        self.negative = negative
        self.measure = 0.0
        self.committed_measure = 0.0
        self.value_t = 1.0
        self.value_c = 1.0
        self.energy_t = 0.0
        self.energy_c = 0.0
        self.maximum_t = definition.a
        self.maximum_c = definition.a
        self.cycles_t = 0
        self.cycles_c = 0

    def set_measure(
        mut self, mut value: Float64, positive: Float64, negative: Float64, energy: Float64
    ):
        var kind = self.definition.kind
        if kind == OORuleKind.Constant:
            if self.family == OORuleFamily.Strength:
                self.value_t = self.definition.a * self.value_c
            return
        if kind == OORuleKind.Energy:
            value = energy
            self.measure = value
            self.energy_t = self.energy_c + value
        elif kind == OORuleKind.Takeda:
            value = negative if self.negative else positive
            self.measure = max(value, self.committed_measure)
        elif kind in [OORuleKind.Ductility, OORuleKind.Pincheira]:
            value = positive if self.negative else negative
            self.measure = value
        elif kind == OORuleKind.Karsan:
            self.measure = max(min(value, self.committed_measure), self.definition.b)
        elif kind == OORuleKind.ACI:
            self.measure = max(abs(value) * (1.0 / abs(self.definition.a)), self.committed_measure)
        elif kind == OORuleKind.Petrangeli:
            self.measure = max(value, self.committed_measure)

    def value(mut self) -> Float64:
        var d = self.definition
        if d.kind == OORuleKind.Constant:
            if self.family != OORuleFamily.Strength:
                self.value_t = d.a * self.value_c
            if self.family == OORuleFamily.Unloading:
                self.value_t += d.b
                return self.value_t
            return self.value_t + d.b
        if d.kind == OORuleKind.Energy:
            if self.energy_t >= d.a:
                return self.value_c
            var beta = pow(self.measure / (d.a - self.energy_t), d.b)
            if self.family == OORuleFamily.Strength and beta > 1.0:
                beta = 1.0
            if self.family == OORuleFamily.Stiffness:
                self.value_t = (1.0 + beta) * self.value_c
            else:
                self.value_t = (1.0 - beta) * self.value_c
            return self.value_t
        if d.kind == OORuleKind.Takeda:
            return 1.0 if self.measure < 1.0 else d.a * pow(1.0 / self.measure, d.b)
        if d.kind == OORuleKind.Karsan:
            var ratio = self.measure / d.a
            var factor = (
                0.145 * ratio * ratio + 0.13 * ratio if ratio
                < 2.0 else 0.707 * (ratio - 2.0) + 0.834
            )
            return factor * d.a
        if d.kind == OORuleKind.Ductility:
            if self.measure < self.committed_measure:
                self.measure = self.committed_measure
                return 1.0
            var sign = -1.0 if self.family == OORuleFamily.Strength else 1.0
            return 1.0 + sign * d.a * (self.measure - d.b) if self.measure > d.b else 1.0
        if d.kind == OORuleKind.Pincheira:
            self.maximum_t = self.maximum_c
            self.cycles_t = self.cycles_c
            if self.measure > self.maximum_c:
                self.maximum_t = self.measure
                self.cycles_t = 0
                return 1.0 + d.b * (self.measure - d.a)
            if self.measure > d.a:
                self.cycles_t += 1
                return 1.0 + d.c * pow(d.d, Float64(self.cycles_t - 1)) * (self.measure - d.a)
            return 1.0
        if d.kind == OORuleKind.ACI:
            if self.measure < 1.0:
                return 1.0
            if self.measure > d.d:
                return d.c
            return 1.0 + (d.c - 1.0) / (d.d - d.b) * (self.measure - d.b)
        if self.measure < d.a:
            return 1.0
        if self.measure > d.c:
            return d.b
        return 1.0 + (d.b - 1.0) / (d.c - d.a) * (self.measure - d.a)

    def commit(mut self):
        self.committed_measure = self.measure
        self.value_c = self.value_t
        self.energy_c = self.energy_t
        self.maximum_c = self.maximum_t
        self.cycles_c = self.cycles_t

    def revert(mut self):
        if self.definition.kind not in [OORuleKind.Energy, OORuleKind.Pincheira]:
            self.measure = self.committed_measure
        self.value_t = self.value_c
        self.energy_t = self.energy_c
        self.maximum_t = self.maximum_c
        self.cycles_t = self.cycles_c


def oo_rule_kind(family: Int, name: String) -> Int:
    if name == "Constant":
        return OORuleKind.Constant
    if name == "Energy":
        return OORuleKind.Energy
    if name == "Ductility":
        return OORuleKind.Takeda if family == OORuleFamily.Unloading else OORuleKind.Ductility
    if family == OORuleFamily.Unloading:
        if name == "Takeda":
            return OORuleKind.Takeda
        if name == "Karsan":
            return OORuleKind.Karsan
    elif family == OORuleFamily.Stiffness and name == "Pincheira":
        return OORuleKind.Pincheira
    elif family == OORuleFamily.Strength:
        if name == "ACI":
            return OORuleKind.ACI
        if name == "Petrangeli":
            return OORuleKind.Petrangeli
    return 0


def oo_rule_count(kind: Int) -> Int:
    if kind in [OORuleKind.Pincheira, OORuleKind.ACI]:
        return 4
    if kind == OORuleKind.Petrangeli:
        return 3
    return 2
