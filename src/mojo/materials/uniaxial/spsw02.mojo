from std.ffi import external_call
from std.math import pi, sqrt

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState, StressTangent


@fieldwise_init
struct SPSW02Step(ImplicitlyCopyable):
    var strain_max: Float64
    var stress_max: Float64
    var intersection_strain: Float64
    var intersection_stress: Float64
    var reversal_strain: Float64
    var reversal_stress: Float64
    var redevelopment: Float64
    var plastic_strain: Float64
    var branch: Int


struct SPSW02History(ImplicitlyCopyable):
    var committed: SPSW02Step
    var trial: SPSW02Step
    var tension: Float64
    var compression: Float64
    var excursion_energy: Float64
    var total_energy: Float64
    var stiffness: Float64
    var gamma: Float64
    var capacity: Float64
    var exponent: Float64
    var residual: Float64

    def __init__(out self, definition: UniMaterialDefinition):
        ref params = definition.parameters.value()[]
        self.stiffness = definition.p0
        self.gamma = params[6]
        self.capacity = self.gamma * definition.p2 * definition.p2 / self.stiffness
        self.exponent = params[7]
        self.residual = params[8] * definition.p2
        self.tension = definition.p2
        self.compression = definition.p3
        self.excursion_energy = 0.0
        self.total_energy = 0.0
        self.committed = SPSW02Step(
            self.tension / definition.p0,
            self.tension,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
        )
        self.trial = self.committed

    def commit(
        mut self,
        strain: Float64,
        stress: Float64,
        previous_strain: Float64,
        previous_stress: Float64,
    ):
        self.committed = self.trial
        if (stress < 0.0 and previous_stress >= 0.0) or (stress == 0.0 and previous_stress > 0.0):
            var zero_strain = previous_strain - previous_stress / self.stiffness
            var increment = 0.5 * previous_stress * (zero_strain - previous_strain)
            self.total_energy = max(0.0, self.total_energy + increment)
            if self.gamma > 9999.0:
                return
            self.excursion_energy = max(0.0, self.excursion_energy + increment)
            var damage = _power(
                self.excursion_energy / (self.capacity - self.total_energy), self.exponent
            )
            if damage > 0.999 or damage < 0.0:
                damage = 0.999
            self.committed.stress_max = (
                1.0 - damage
            ) * self.committed.stress_max + damage * self.residual
            self.tension = (1.0 - damage) * self.tension + damage * self.residual
            if self.compression > self.tension:
                self.compression = self.tension
            self.excursion_energy = 0.0
        elif stress > 0.0:
            var energy = 0.5 * (stress + previous_stress) * (strain - previous_strain)
            self.excursion_energy += energy
            self.total_energy += energy


def spsw02_geometry_strengths(
    E: Float64, fy: Float64, thickness: Float64, height: Float64, width: Float64
) -> Tuple[Float64, Float64]:
    var aspect = height / width
    var buckling_factor = 5.6 + 8.98 / aspect / aspect
    if aspect > 1.0:
        buckling_factor = 8.98 + 5.6 / aspect / aspect
    var slenderness = width / thickness
    var compression = (
        buckling_factor * pi * pi * E / (12.0 * (1.0 - 0.3 * 0.3) * slenderness * slenderness)
    )
    return (sqrt(fy * fy - 0.75 * compression * compression) - 0.5 * compression, compression)


def _power(base: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](base, exponent)


def _envelope(
    s: SPSW02Step, strain: Float64, hardening: Float64, exponent: Float64
) -> StressTangent:
    var stress_span = s.intersection_stress - s.reversal_stress
    var strain_span = s.intersection_strain - s.reversal_strain
    var ratio = (strain - s.reversal_strain) / strain_span
    var b = hardening / (stress_span / strain_span)
    var power = 1.0 + _power(abs(ratio), exponent)
    var root = _power(power, 1.0 / exponent)
    var stress = (b * ratio + (1.0 - b) * ratio / root) * stress_span + s.reversal_stress
    var tangent = b + (1.0 - b) / (power * root)
    return StressTangent(stress, tangent * (stress_span / strain_span))


def _start_tension(
    mut s: SPSW02Step,
    strain: Float64,
    stress: Float64,
    Ft: Float64,
    Esh: Float64,
    yield_strain: Float64,
):
    s.branch = 21
    s.reversal_strain = strain
    s.reversal_stress = stress
    var stiffness = (Ft - stress) / (s.strain_max - strain)
    s.intersection_strain = (Ft - Esh * yield_strain - stress + stiffness * strain) / (
        stiffness - Esh
    )
    s.intersection_stress = Ft + Esh * (s.intersection_strain - yield_strain)


def spsw02_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    ref h = state.spsw02[0]
    ref p = definition.parameters.value()[]
    var E = definition.p0
    var Ft = h.tension
    var Fc = h.compression
    var increment = strain - state.eps_c
    var yield_t = definition.p2 / E
    var yield_c = definition.p3 / E
    var hardening = definition.p1 * E
    var unload = p[0] * E
    var small = 1.0e-15 * E
    var exponent = p[4]
    h.trial = h.committed
    ref s = h.trial
    var redevelop_stress = p[2] * s.stress_max
    state.eps_t = strain

    if s.branch == 0:
        if abs(strain) <= yield_c:
            state.sig_t = strain * E
            state.tangent_t = E
        elif strain < -yield_c:
            if increment > 0.0:
                s.branch = 11
            else:
                state.sig_t = -Fc
                state.tangent_t = small
        elif strain > yield_c:
            s.branch = 21
            s.reversal_strain = 0.0
            s.reversal_stress = 0.0
            s.intersection_strain = yield_t
            s.intersection_stress = Ft

    if s.branch == 11:
        if increment > 0.0:
            if state.eps_c > s.plastic_strain - 2.0 * Fc / unload:
                s.branch = 12
            else:
                s.branch = 13
                s.redevelopment = (
                    s.plastic_strain
                    - p[3] * (s.plastic_strain - (state.eps_c + Fc / unload))
                    + redevelop_stress / E
                )
                s.reversal_strain = state.eps_c
                s.reversal_stress = state.sig_c
                s.intersection_strain = s.reversal_strain - (s.reversal_stress - p[1] * Fc) / unload
                s.intersection_stress = p[1] * Fc
        else:
            state.sig_t = -Fc
            state.tangent_t = small

    if s.branch == 12:
        state.sig_t = state.sig_c + unload * increment
        state.tangent_t = unload
        var unloading_stress = E * (strain - s.plastic_strain)
        if state.sig_t <= -Fc:
            s.branch = 11
            state.sig_t = -Fc
            state.tangent_t = small
        elif state.sig_t <= unloading_stress:
            state.sig_t = unloading_stress
            state.tangent_t = E
            _start_tension(s, strain, state.sig_t, Ft, hardening, yield_t)
            return

    if s.branch == 13:
        if strain > s.redevelopment:
            _start_tension(s, s.redevelopment, redevelop_stress, Ft, hardening, yield_t)
        else:
            var slope = (redevelop_stress - s.intersection_stress) / (
                s.redevelopment - s.intersection_strain
            )
            if state.sig_c + unload * increment <= -Fc:
                s.branch = 11
                state.sig_t = -Fc
                state.tangent_t = small
            else:
                var response = _envelope(s, strain, slope, exponent)
                state.sig_t = response.stress
                state.tangent_t = response.tangent

    if s.branch == 21:
        if state.eps_c > s.strain_max:
            s.stress_max = state.sig_c
            s.strain_max = state.eps_c
        if s.strain_max > p[5] * yield_t:
            if increment > 0.0:
                if strain < s.strain_max:
                    state.tangent_t = (s.stress_max - s.reversal_stress) / (
                        s.strain_max - s.reversal_strain
                    )
                    state.sig_t = state.sig_c + state.tangent_t * increment
                else:
                    state.tangent_t = definition.p4 * E
                    state.sig_t = state.sig_c + state.tangent_t * increment
                    var residual = p[8] * definition.p2
                    if state.sig_t < residual:
                        state.sig_t = residual
                        state.tangent_t = small
                return
            else:
                state.sig_t = state.sig_c + E * increment
                s.reversal_strain = strain
                s.reversal_stress = state.sig_t
                state.tangent_t = E
        else:
            state.sig_t = state.sig_c + E * increment
            state.tangent_t = E
            if state.sig_t > -Fc:
                var response = _envelope(s, strain, hardening, exponent)
                if state.sig_t >= response.stress:
                    state.sig_t = response.stress
                    state.tangent_t = response.tangent
                return
        if state.sig_t <= -Fc:
            s.branch = 11
            state.sig_t = -Fc
            state.tangent_t = small
            s.plastic_strain = state.eps_c - state.sig_c / E
