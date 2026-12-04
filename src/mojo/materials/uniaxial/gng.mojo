struct GNGHistory(ImplicitlyCopyable, Movable):
    var modulus: Float64
    var yield_stress: Float64
    var ratchet_step: Float64
    var hardening_ratio: Float64
    var engagement_strain: Float64
    var yield_strain: Float64
    var plastic_demand: Float64
    var ratchet_count: Int

    def __init__(
        out self, modulus: Float64, yield_stress: Float64, ratchet_step: Float64, ratio: Float64
    ):
        self.modulus = modulus
        self.yield_stress = yield_stress
        self.ratchet_step = ratchet_step
        self.hardening_ratio = ratio
        self.engagement_strain = 0.0
        self.yield_strain = yield_stress / modulus
        self.plastic_demand = 0.0
        self.ratchet_count = 0

    def response(self, kind: String) -> Float64:
        return self.plastic_demand if kind == "demand" else Float64(self.ratchet_count)

    def evaluate(self, strain: Float64, committed_strain: Float64) -> Tuple[Float64, Float64]:
        var stress = 0.0
        var tangent = 0.0
        if strain > committed_strain and strain >= self.yield_strain:
            tangent = self.hardening_ratio * self.modulus
            stress = self.yield_stress + tangent * (strain - self.yield_strain)
        elif strain > self.engagement_strain:
            tangent = self.modulus
            stress = tangent * (strain - self.engagement_strain)
        if strain < 0.0:
            tangent = 0.0
        return (stress, tangent)

    def commit(
        mut self,
        strain: Float64,
        stress: Float64,
        committed_strain: Float64,
        committed_stress: Float64,
    ):
        if strain > committed_strain:
            if strain >= self.yield_strain:
                self.engagement_strain = strain - stress / self.modulus
                self.plastic_demand += strain - max(committed_strain, self.yield_strain)
        elif strain <= self.engagement_strain:
            if strain < self.engagement_strain - self.ratchet_step:
                self.engagement_strain -= self.ratchet_step
                self.ratchet_count += 1
                self.yield_strain = self.engagement_strain + self.yield_stress / self.modulus
        elif committed_stress > self.yield_stress:
            self.yield_stress = committed_stress
            self.yield_strain = self.engagement_strain + self.yield_stress / self.modulus
