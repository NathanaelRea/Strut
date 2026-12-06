@fieldwise_init
struct ElasticPPGapParameters(ImplicitlyCopyable, Movable):
    var modulus: Float64
    var yield_stress: Float64
    var gap: Float64
    var hardening_ratio: Float64
    var accumulates_damage: Bool

    def initial_tangent(self) -> Float64:
        if (self.yield_stress >= 0.0 and self.gap > 0.0) or (
            self.yield_stress < 0.0 and self.gap < 0.0
        ):
            return 0.0
        return self.modulus


struct ElasticPPGapHistory(ImplicitlyCopyable, Movable):
    var parameters: ElasticPPGapParameters
    var edges: ElasticPPGapEdges

    def __init__(out self, parameters: ElasticPPGapParameters):
        self.parameters = parameters
        self.edges = ElasticPPGapEdges(parameters)

    def evaluate(self, strain: Float64) -> Tuple[Float64, Float64]:
        return self.edges.evaluate(self.parameters, strain)

    def commit(mut self, strain: Float64, stress: Float64):
        self.edges.commit(self.parameters, strain, stress)


struct ElasticPPGapEdges(ImplicitlyCopyable, Movable):
    var gap_edge: Float64
    var yield_edge: Float64

    def __init__(out self, parameters: ElasticPPGapParameters):
        self.gap_edge = parameters.gap
        self.yield_edge = parameters.yield_stress / parameters.modulus + parameters.gap

    def evaluate(self, p: ElasticPPGapParameters, strain: Float64) -> Tuple[Float64, Float64]:
        var direction = 1.0 if p.yield_stress >= 0.0 else -1.0
        if direction * strain > direction * self.yield_edge:
            var stress = (
                p.yield_stress
                + (strain - p.gap - p.yield_stress / p.modulus) * p.hardening_ratio * p.modulus
            )
            return (stress, p.hardening_ratio * p.modulus)
        if direction * strain < direction * self.gap_edge:
            return (0.0, 0.0)
        return (p.modulus * (strain - self.gap_edge), p.modulus)

    def commit(mut self, p: ElasticPPGapParameters, strain: Float64, stress: Float64):
        var direction = 1.0 if p.yield_stress >= 0.0 else -1.0
        if direction * strain > direction * self.yield_edge:
            self.yield_edge = strain
            self.gap_edge = strain - stress / p.modulus
        elif (
            direction * strain < direction * self.gap_edge
            and direction * strain > direction * p.gap
            and not p.accumulates_damage
        ):
            self.yield_edge = (strain - p.hardening_ratio * p.gap) / (
                1.0 - p.hardening_ratio
            ) + p.yield_stress / p.modulus
            self.gap_edge = strain
