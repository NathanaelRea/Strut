from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


@fieldwise_init
struct AxialSpringParameters(ImplicitlyCopyable, Movable):
    var compression_elastic: Float64
    var tension_elastic: Float64
    var tension_yield_slope: Float64
    var compression_yield_slope: Float64
    var tension_yield_force: Float64
    var compression_yield_force: Float64
    var crack_force: Float64
    var tension_yield: Float64
    var compression_yield: Float64
    var crack: Float64
    var hardening_slope: Float64
    var hardening: Float64
    var hardening_force: Float64
    var tension_reversal: Float64

    def __init__(out self, definition: UniMaterialDefinition):
        self.compression_elastic = definition.p0
        self.tension_yield_force = definition.p1
        self.compression_yield_force = definition.p2
        self.tension_elastic = definition.p3 * definition.p0
        self.tension_yield_slope = definition.p4 * definition.p0
        self.compression_yield_slope = definition.p5 * definition.p0
        self.crack_force = definition.p6
        self.tension_yield = self.tension_yield_force / self.tension_elastic
        self.compression_yield = self.compression_yield_force / self.compression_elastic
        self.crack = self.crack_force / self.compression_elastic
        self.hardening_slope = definition.p7 * definition.p0
        self.hardening = definition.p8 * self.tension_yield
        self.hardening_force = (
            self.tension_yield_slope * (self.hardening - self.tension_yield)
            + self.tension_yield_force
        )
        self.tension_reversal = (
            self.tension_elastic * self.crack
            - self.tension_yield_slope * self.tension_yield
            + self.tension_yield_force
            - self.crack_force
        ) / (self.tension_elastic - self.tension_yield_slope)

    def tension_intersection(self, anchor: Float64, force: Float64) -> Float64:
        return (
            self.tension_elastic * anchor
            - self.tension_yield_slope * self.tension_yield
            + self.tension_yield_force
            - force
        ) / (self.tension_elastic - self.tension_yield_slope)

    def compression_intersection(self, zero: Float64) -> Float64:
        return (
            self.compression_elastic * zero
            - self.compression_yield_slope * self.compression_yield
            + self.compression_yield_force
        ) / (self.compression_elastic - self.compression_yield_slope)


struct AxialSpringHistory(ImplicitlyCopyable, Movable):
    var trial_stage: Int
    var committed_stage: Int
    var zero_compression: Float64
    var hardening_crossing: Float64
    var reversal_strain: SIMD[DType.float64, 8]
    var reversal_force: SIMD[DType.float64, 8]

    def __init__(out self):
        self.trial_stage = 1
        self.committed_stage = 1
        self.zero_compression = 0.0
        self.hardening_crossing = 0.0
        self.reversal_strain = SIMD[DType.float64, 8](0.0)
        self.reversal_force = SIMD[DType.float64, 8](0.0)

    def remember(mut self, point: Int, strain: Float64, force: Float64):
        self.reversal_strain[point - 1] = strain
        self.reversal_force[point - 1] = force

    def commit(mut self):
        self.committed_stage = self.trial_stage

    def revert(mut self):
        self.trial_stage = self.committed_stage

    def compression_unload(
        mut self,
        p: AxialSpringParameters,
        unload_point: Int,
        yield_point: Int,
        committed: Float64,
        force: Float64,
    ):
        self.remember(unload_point, committed, force)
        self.zero_compression = -force / p.compression_elastic + committed
        var crossing = p.tension_intersection(self.zero_compression, 0.0)
        self.remember(yield_point, crossing, p.tension_elastic * (crossing - self.zero_compression))

    def initial_stage(self, p: AxialSpringParameters, strain: Float64, hardening: Bool) -> Int:
        if strain < p.compression_yield:
            return 5 if hardening else 6
        if strain <= 0.0:
            return 1
        if strain <= p.tension_yield:
            return 2
        if not hardening or strain <= p.hardening:
            return 3
        return 4

    def compression_reload_stage(
        self, p: AxialSpringParameters, strain: Float64, hardening: Bool
    ) -> Int:
        if strain <= self.zero_compression:
            return 10 if hardening else 7
        if strain <= self.reversal_strain[5 if hardening else 4]:
            return 11 if hardening else 8
        if strain <= p.tension_yield:
            return 12 if hardening else 9
        if not hardening or strain <= p.hardening:
            return 3
        return 4

    def simple_stage(
        mut self,
        p: AxialSpringParameters,
        strain: Float64,
        committed: Float64,
        force: Float64,
    ) -> Int:
        var stage = self.trial_stage
        if stage in [1, 2]:
            return self.initial_stage(p, strain, False)
        if stage == 3:
            if strain >= committed:
                return 3
            self.remember(1, committed, force)
            if strain > p.crack:
                return 4
            if strain > p.compression_yield:
                return 6
        elif stage == 4:
            if strain <= committed:
                return 4 if strain > p.crack else 1 if strain > p.compression_yield else 6
            self.remember(2, committed, force)
            var crossing = p.tension_intersection(committed, force)
            self.remember(
                3,
                crossing,
                p.tension_yield_slope * (crossing - p.tension_yield) + p.tension_yield_force,
            )
            return 3 if strain > crossing else 5
        elif stage == 5:
            if strain > self.reversal_strain[2]:
                return 3
            if strain > self.reversal_strain[1]:
                return 5
            return 4 if strain > p.crack else 1 if strain > p.compression_yield else 6
        elif stage == 6:
            if strain <= committed:
                return 6
            self.compression_unload(p, 4, 5, committed, force)
            return self.compression_reload_stage(p, strain, False)
        elif stage in [7, 8]:
            return 6 if strain <= self.reversal_strain[3] else self.compression_reload_stage(
                p, strain, False
            )
        elif stage == 9:
            if strain >= committed:
                return 9 if strain <= p.tension_yield else 3
            self.remember(5, committed, force)
            self.zero_compression = -force / p.tension_elastic + committed
            var crossing = p.compression_intersection(self.zero_compression)
            self.remember(
                4,
                crossing,
                p.compression_yield_slope * (crossing - p.compression_yield)
                + p.compression_yield_force,
            )
            if strain <= crossing:
                return 6
            return 7 if strain <= self.zero_compression else 8
        return stage

    def hardening_stage(
        mut self,
        p: AxialSpringParameters,
        strain: Float64,
        committed: Float64,
        force: Float64,
    ) -> Int:
        var stage = self.trial_stage
        if stage in [1, 2]:
            return self.initial_stage(p, strain, True)
        if stage == 3:
            if strain >= committed:
                return 2 if strain <= p.tension_yield else 3 if strain <= p.hardening else 4
            self.remember(1, committed, force)
            if committed <= p.tension_reversal:
                var crossing = (-p.tension_elastic * committed + force) / (
                    p.compression_elastic - p.tension_elastic
                )
                self.remember(7, crossing, p.compression_elastic * crossing)
                return 8 if strain >= crossing else 1 if strain >= p.compression_yield else 5
            var crossing = (p.tension_elastic * committed - force) / (
                p.tension_elastic - p.tension_yield_slope
            )
            self.remember(2, crossing, p.tension_yield_slope * crossing)
            return (
                6 if strain
                >= crossing else 7 if strain
                >= p.crack else 1 if strain
                >= p.compression_yield else 5
            )
        if stage == 4:
            if strain >= committed:
                return 4
            self.remember(3, committed, force)
            var crossing = (p.tension_elastic * committed - force) / (
                p.tension_elastic - p.tension_yield_slope
            )
            var crossing_force = p.tension_yield_slope * crossing
            self.remember(4, crossing, crossing_force)
            var unload_slope = (p.crack_force - crossing_force) / (p.crack - crossing)
            var hardening_crossing = (
                p.hardening_force
                - p.crack_force
                - p.tension_elastic * p.hardening
                + unload_slope * p.crack
            ) / (unload_slope - p.tension_elastic)
            self.hardening_crossing = hardening_crossing
            self.remember(
                2, hardening_crossing, p.crack_force + unload_slope * (hardening_crossing - p.crack)
            )
            if strain > crossing:
                return 9
            if strain > hardening_crossing:
                return 13
            if strain > p.crack:
                return 7
            if strain >= p.compression_yield and strain < p.crack:
                return 1
            if strain < p.compression_yield:
                return 5
        elif stage == 5:
            if strain <= committed:
                return 5
            self.compression_unload(p, 5, 6, committed, force)
            return self.compression_reload_stage(p, strain, True)
        elif stage in [6, 8]:
            var crossing = self.reversal_strain[1 if stage == 6 else 6]
            if strain > p.hardening:
                return 4
            if strain > self.reversal_strain[0]:
                return 3
            if strain > crossing:
                return stage
            if stage == 6 and strain > p.crack:
                return 7
            return 1 if strain > p.compression_yield else 5
        elif stage == 7:
            if strain <= committed:
                return 7 if strain > p.crack else 1 if strain > p.compression_yield else 5
            self.remember(2, committed, force)
            var crossing = p.tension_intersection(committed, force)
            self.remember(
                1,
                crossing,
                p.tension_yield_slope * (crossing - p.tension_yield) + p.tension_yield_force,
            )
            return 4 if strain > p.hardening else 3 if strain > crossing else 6
        elif stage in [9, 13]:
            if stage == 9:
                if strain > self.reversal_strain[2]:
                    return 4
                if strain > self.reversal_strain[3]:
                    return 9
            elif strain > committed:
                self.remember(4, committed, force)
                var crossing = (
                    p.tension_elastic * committed
                    - p.hardening_slope * p.hardening
                    + p.hardening_force
                    - force
                ) / (p.tension_elastic - p.hardening_slope)
                self.remember(
                    3, crossing, p.hardening_slope * (crossing - p.hardening) + p.hardening_force
                )
                return 4 if strain > crossing else 9
            if strain > self.hardening_crossing:
                return 13
            return 7 if strain > p.crack else 1 if strain > p.compression_yield else 5
        elif stage in [10, 11]:
            return 5 if strain <= self.reversal_strain[4] else self.compression_reload_stage(
                p, strain, True
            )
        elif stage == 12:
            if strain >= committed:
                return 12 if strain <= p.tension_yield else 3 if strain <= p.hardening else 4
            self.remember(6, committed, force)
            self.zero_compression = -force / p.tension_elastic + committed
            var crossing = p.compression_intersection(self.zero_compression)
            self.remember(5, crossing, p.compression_elastic * (crossing - self.zero_compression))
            if strain <= crossing:
                return 5
            return 10 if strain <= self.zero_compression else 11
        return stage

    def line(self, p: AxialSpringParameters, hardening: Bool) -> Tuple[Float64, Float64, Float64]:
        var stage = self.trial_stage
        if stage == 1:
            return (p.compression_elastic, 0.0, 0.0)
        if stage == 2:
            return (p.tension_elastic, 0.0, 0.0)
        if stage == 3:
            return (p.tension_yield_slope, p.tension_yield, p.tension_yield_force)
        if stage == (5 if hardening else 6):
            return (p.compression_yield_slope, p.compression_yield, p.compression_yield_force)
        if not hardening:
            if stage == 4:
                return (
                    (p.crack_force - self.reversal_force[0]) / (p.crack - self.reversal_strain[0]),
                    self.reversal_strain[0],
                    self.reversal_force[0],
                )
            if stage == 5:
                return (p.tension_elastic, self.reversal_strain[1], self.reversal_force[1])
            if stage == 7:
                return (p.compression_elastic, self.reversal_strain[3], self.reversal_force[3])
            if stage == 8:
                return (p.tension_elastic, self.zero_compression, 0.0)
            return (p.tension_yield_slope, self.reversal_strain[4], self.reversal_force[4])
        if stage == 4:
            return (p.hardening_slope, p.hardening, p.hardening_force)
        if stage in [6, 8, 9]:
            var point = 0 if stage == 6 else 6 if stage == 8 else 2
            return (p.tension_elastic, self.reversal_strain[point], self.reversal_force[point])
        if stage in [7, 13]:
            var point = 1 if stage == 7 else 3
            return (
                (p.crack_force - self.reversal_force[point])
                / (p.crack - self.reversal_strain[point]),
                p.crack,
                p.crack_force,
            )
        if stage == 10:
            return (p.compression_elastic, self.reversal_strain[4], self.reversal_force[4])
        if stage == 11:
            return (p.tension_elastic, self.zero_compression, 0.0)
        return (p.tension_yield_slope, self.reversal_strain[5], self.reversal_force[5])


def axial_spring_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var parameters = AxialSpringParameters(definition)
    var hardening = definition.p9 > 0.0
    ref history = state.axial_spring[0]
    history.trial_stage = history.hardening_stage(
        parameters, strain, state.eps_c, state.sig_c
    ) if hardening else history.simple_stage(parameters, strain, state.eps_c, state.sig_c)
    var line = history.line(parameters, hardening)
    state.eps_t = strain
    state.sig_t = line[0] * (strain - line[1]) + line[2]
    state.tangent_t = line[0]
