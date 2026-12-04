from materials.asd_concrete_hardening import ASDHardeningLaw, asd_strength_laws


struct ASDConcrete1DOptions(ImplicitlyCopyable, Movable):
    var viscosity: Float64
    var tangent: Bool
    var implex: Bool
    var extrapolation: Float64
    var control: Bool
    var tolerance: Float64
    var minimum_step: Float64
    var regularize: Bool
    var reference_length: Float64

    def __init__(out self):
        self.viscosity = 0.0
        self.tangent = False
        self.implex = False
        self.extrapolation = 1.0
        self.control = False
        self.tolerance = 0.05
        self.minimum_step = 0.01
        self.regularize = False
        self.reference_length = 1.0

    def __init__(out self, values: List[Float64]):
        self.viscosity = values[0]
        self.tangent = values[1] != 0.0
        self.implex = values[2] != 0.0
        self.extrapolation = values[3]
        self.control = values[4] != 0.0
        self.tolerance = values[5]
        self.minimum_step = values[6]
        self.regularize = values[7] != 0.0
        self.reference_length = values[8]

    def parameters(self) -> List[Float64]:
        return [
            self.viscosity,
            1.0 if self.tangent else 0.0,
            1.0 if self.implex else 0.0,
            self.extrapolation,
            1.0 if self.control else 0.0,
            self.tolerance,
            self.minimum_step,
            1.0 if self.regularize else 0.0,
            self.reference_length,
        ]


def asd_concrete_1d_curves(
    options: ASDConcrete1DOptions,
    fc: Float64,
    ft: Float64,
) -> List[Float64]:
    var values = options.parameters()
    values.extend([1.0, fc, ft])
    return values^


def asd_concrete_1d_tables(
    options: ASDConcrete1DOptions,
    tension_strain: List[Float64],
    tension_stress: List[Float64],
    tension_damage: List[Float64],
    compression_strain: List[Float64],
    compression_stress: List[Float64],
    compression_damage: List[Float64],
) -> List[Float64]:
    var values = options.parameters()
    values.append(0.0)
    values.append(Float64(len(tension_strain)))
    values.append(Float64(len(compression_strain)))
    values.extend(tension_strain.copy())
    values.extend(tension_stress.copy())
    for i in range(len(tension_strain)):
        values.append(tension_damage[i] if len(tension_damage) > 0 else 0.0)
    values.extend(compression_strain.copy())
    values.extend(compression_stress.copy())
    for i in range(len(compression_strain)):
        values.append(compression_damage[i] if len(compression_damage) > 0 else 0.0)
    return values^


def _read_table(values: List[Float64], start: Int, count: Int, modulus: Float64) -> ASDHardeningLaw:
    var strains: List[Float64] = []
    var stresses: List[Float64] = []
    var damage: List[Float64] = []
    for i in range(count):
        strains.append(values[start + i])
        stresses.append(values[start + count + i])
        damage.append(values[start + count * 2 + i])
    return ASDHardeningLaw(modulus, strains, stresses, damage)


@fieldwise_init
struct _Response(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64
    var effective_stress: Float64
    var tangent: Float64
    var tension: Float64
    var compression: Float64
    var tension_damage: Float64
    var compression_damage: Float64
    var projection: Float64


struct ASDConcrete1DHistory(ImplicitlyCopyable, Movable):
    var modulus: Float64
    var options: ASDConcrete1DOptions
    var tensile: ASDHardeningLaw
    var compressive: ASDHardeningLaw
    var trial: _Response
    var committed: _Response
    var old_tension: Float64
    var old_compression: Float64
    var energy: Float64
    var time: Float64
    var committed_time: Float64
    var first_time: Float64
    var controlled_error: Float64
    var committed_once: Bool
    var regularized: Bool
    var length: Float64

    def __init__(out self, modulus: Float64, values: List[Float64]):
        self.modulus = modulus
        self.options = ASDConcrete1DOptions(values)
        if values[9] != 0.0:
            var generated = asd_strength_laws(
                modulus,
                values[10],
                values[11],
                self.options.reference_length,
                self.options.regularize,
            )
            self.tensile = generated[0]
            self.compressive = generated[1]
            self.options.reference_length = generated[2]
        else:
            var nt = Int(values[10])
            var nc = Int(values[11])
            self.tensile = _read_table(values, 12, nt, modulus)
            self.compressive = _read_table(values, 12 + nt * 3, nc, modulus)
        self.trial = _Response(0.0, 0.0, 0.0, modulus, 0.0, 0.0, 0.0, 0.0, 0.5)
        self.committed = self.trial
        self.old_tension = 0.0
        self.old_compression = 0.0
        self.energy = 0.0
        self.time = 0.0
        self.committed_time = 0.0
        self.first_time = 0.0
        self.controlled_error = 0.0
        self.committed_once = False
        self.regularized = False
        self.length = 1.0

    def __init__(out self, *, copy: Self):
        self.modulus = copy.modulus
        self.options = copy.options
        self.tensile = copy.tensile
        self.compressive = copy.compressive
        self.trial = copy.trial
        self.committed = copy.committed
        self.old_tension = copy.old_tension
        self.old_compression = copy.old_compression
        self.energy = copy.energy
        self.time = copy.time
        self.committed_time = copy.committed_time
        self.first_time = copy.first_time
        self.controlled_error = copy.controlled_error
        self.committed_once = copy.committed_once
        self.regularized = copy.regularized
        self.length = copy.length

    def _compute(self, strain: Float64, explicit: Bool) -> _Response:
        var e = self.modulus
        var e_stress = self.committed.effective_stress + e * (strain - self.committed.strain)
        var projection = self.committed.projection if explicit else (
            1.0 if e_stress > 0.0 else 0.0 if e_stress < 0.0 else 0.5
        )
        var compression = 1.0 - projection
        var s_t = projection * e_stress
        var s_c = compression * e_stress
        var old_t = self.tensile.evaluate(self.committed.tension)
        var old_c = self.compressive.evaluate(self.committed.compression)
        var plastic_t = old_t.plastic_strain(e)
        var plastic_c = old_c.plastic_strain(e)
        var x_t = old_t.x
        var x_c = old_c.x
        if explicit:
            var ratio = (
                self.time / self.committed_time * self.options.extrapolation if self.committed_time
                > 0.0 else 1.0
            )
            x_t += ratio * (x_t - self.old_tension)
            x_c += ratio * (x_c - self.old_compression)
        else:
            var viscosity = self.options.viscosity
            var old = (
                viscosity / (viscosity + self.time) if self.time > 0.0 and viscosity > 0.0 else 0.0
            )
            var new = (
                self.time / (viscosity + self.time) if self.time > 0.0 and viscosity > 0.0 else 1.0
            )
            var trial_t = s_t / e + plastic_t
            var trial_c = -s_c / e + plastic_c
            if trial_t > x_t:
                x_t = old * x_t + new * trial_t
            if trial_c > x_c:
                x_c = old * x_c + new * trial_c
        var point_t = self.tensile.evaluate(x_t)
        var point_c = self.compressive.evaluate(x_c)
        var effective_t = (point_t.x - plastic_t) * e
        var effective_c = (point_c.x - plastic_c) * e
        var p_t = 1.0 - point_t.effective / effective_t if effective_t > 0.0 else 0.0
        var p_c = 1.0 - point_c.effective / effective_c if effective_c > 0.0 else 0.0
        var dt = point_t.damage + p_t - point_t.damage * p_t
        var dc = point_c.damage + p_c - point_c.damage * p_c
        return _Response(
            strain,
            (1.0 - dt) * s_t + (1.0 - dc) * s_c,
            (1.0 - p_t) * s_t + (1.0 - p_c) * s_c,
            (1.0 - dt * projection - dc * compression) * e,
            x_t,
            x_c,
            dt,
            dc,
            projection,
        )

    def evaluate(mut self, strain: Float64, dt: Float64) -> Tuple[Float64, Float64]:
        if not self.regularized:
            if self.options.regularize:
                self.tensile.regularize(self.length, self.options.reference_length)
                self.compressive.regularize(self.length, self.options.reference_length)
            self.regularized = True
        self.time = dt
        if not self.committed_once:
            self.committed_time = self.time
            self.first_time = self.time
        var explicit = self.options.implex
        self.trial = self._compute(strain, explicit)
        if self.options.tangent and not explicit:
            var step = (self.tensile.strain_tolerance + self.compressive.strain_tolerance) / 2.0
            var perturbed = self._compute(strain + step, False)
            self.trial.tangent = (perturbed.stress - self.trial.stress) / step
        elif explicit and self.options.control:
            var implicit = self._compute(strain, False)
            self.controlled_error = _damage_error(self.trial, implicit)
        return (self.trial.stress, self.trial.tangent)

    def commit(mut self) -> Float64:
        if self.options.implex:
            var implicit = self._compute(self.trial.strain, False)
            self.controlled_error = _damage_error(self.trial, implicit)
            implicit.tangent = self.trial.tangent
            self.trial = implicit
        self.energy += (
            0.5
            * (self.committed.stress + self.trial.stress)
            * (self.trial.strain - self.committed.strain)
        )
        self.old_tension = self.committed.tension
        self.old_compression = self.committed.compression
        self.committed = self.trial
        self.committed_time = self.time
        self.committed_once = True
        return self.trial.stress

    def revert(mut self):
        var tangent = self.trial.tangent
        self.trial = self.committed
        self.trial.tangent = tangent
        self.time = self.committed_time

    def needs_step_reduction(self) -> Bool:
        return (
            self.options.implex
            and self.options.control
            and self.controlled_error > self.options.tolerance
            and self.time >= self.options.minimum_step * self.first_time
        )

    def response(self, quantity: String) -> List[Float64]:
        var name = quantity.lower()
        if name == "damage":
            return [
                self.tensile.evaluate(self.trial.tension).damage,
                self.compressive.evaluate(self.trial.compression).damage,
            ]
        if name == "equivalentplasticstrain":
            return [
                self.tensile.evaluate(self.trial.tension).plastic_strain(self.modulus),
                self.compressive.evaluate(self.trial.compression).plastic_strain(self.modulus),
            ]
        if name == "equivalenttotalstrain":
            return [self.trial.tension, self.trial.compression]
        if name in ["cw", "crackwidth"]:
            var start = self.tensile.fracture_energy()[1]
            return [
                max(self.trial.tension - self.tensile.points[start].x, 0.0) * self.length
            ] if start >= 0 else [0.0]
        if name == "implexerror":
            return [self.controlled_error]
        if name == "time":
            return [self.time, self.committed_time, self.first_time]
        var result: List[Float64] = []
        if name in ["te", "ts", "tq", "ce", "cs", "cq"]:
            var curve = self.tensile if name in ["te", "ts", "tq"] else self.compressive
            for point in curve.points:
                result.append(
                    point.x if name
                    in ["te", "ce"] else point.stress if name
                    in ["ts", "cs"] else point.effective
                )
        return result^


def _damage_error(first: _Response, second: _Response) -> Float64:
    return max(
        abs(first.tension_damage - second.tension_damage),
        abs(first.compression_damage - second.compression_damage),
    )


def asd_concrete_1d_check_table(
    strain: List[Float64], stress: List[Float64], damage: List[Float64]
) raises:
    if (
        len(strain) == 0
        or len(strain) != len(stress)
        or (len(damage) > 0 and len(damage) != len(strain))
    ):
        raise Error("ASDConcrete1D requires matching hardening strain, stress and damage lists")
    var has_strain = False
    var has_stress = False
    for i in range(len(strain)):
        has_strain = has_strain or strain[i] != 0.0
        has_stress = has_stress or stress[i] != 0.0
    if not has_strain or not has_stress:
        raise Error("ASDConcrete1D hardening laws require nonzero strain and stress")
