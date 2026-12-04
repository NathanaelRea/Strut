from std.math import pow
from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


struct SteelFractureDIHistory(ImplicitlyCopyable, Movable):
    var damage: Float64
    var last_stress: Float64
    var last_stress_increment: Float64
    var tensile_range: Float64
    var compressive_range: Float64
    var start: Bool
    var in_contact: Bool
    var opening: Bool
    var contact_strain: Float64
    var unloading_zero: Float64
    var compression_yield: Float64
    var compression_force: Float64
    var opening_limit: Float64

    def __init__(out self):
        self.damage = 0.0
        self.last_stress = 0.0
        self.last_stress_increment = 0.0
        self.tensile_range = 0.0
        self.compressive_range = 0.0
        self.start = True
        self.in_contact = False
        self.opening = False
        self.contact_strain = 0.0
        self.unloading_zero = 0.0
        self.compression_yield = 0.0
        self.compression_force = 0.0
        self.opening_limit = 0.0

    def response(self, name: String, fracture_limit: Float64) -> Float64:
        if name == "damage":
            return self.damage
        return Float64(Int(self.damage > fracture_limit))

    def accumulate_damage(
        mut self,
        stress: Float64,
        critical_stress: Float64,
        recovery: Float64,
        threshold: Float64,
        fracture_limit: Float64,
    ):
        if self.damage > fracture_limit:
            return
        if self.start:
            self.start = False
            self.last_stress = stress
            return
        var change = stress - self.last_stress
        var direction = self.last_stress_increment if change == 0.0 else change
        if abs(stress) > threshold:
            if direction > 0.0 and stress > threshold:
                self.tensile_range += abs(change)
            elif self.compressive_range + abs(change) < self.tensile_range:
                self.compressive_range += abs(change)
        self.damage = max(
            0.0, (self.tensile_range - self.compressive_range * recovery) / critical_stress
        )
        self.last_stress = stress
        self.last_stress_increment = change


def steel_fracture_di_set_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var tensile_yield = definition.p0
    var compressive_yield = definition.p1
    var modulus = definition.p2
    var ratio = definition.p3
    var hardening = ratio * modulus
    var tensile_strain = tensile_yield / modulus
    var compressive_strain = compressive_yield / modulus
    var committed_strain = state.eps_c
    var committed_stress = state.sig_c
    var increment = strain - committed_strain
    var previous_trial_stress = state.sig_t

    var minimum = state.s2_epsmin_c
    var maximum = state.s2_epsmax_c
    var plastic_strain = state.s2_epspl_c
    var intersection_strain = state.s2_epss0_c
    var intersection_stress = state.s2_sigs0_c
    var reverse_strain = state.s2_epsr_c
    var reverse_stress = state.s2_sigr_c
    var branch = state.s2_kon_c

    ref trial = state.steel_fracture_di[1]
    var compression_force = trial.compression_force
    trial = state.steel_fracture_di[0]
    # OpenSees keeps this trial force outside the committed fracture coordinates.
    trial.compression_force = compression_force
    state.eps_t = strain

    if branch in [0, 3]:
        if abs(increment) < 2.220446049250313e-15:
            state.sig_t = 0.0
            state.tangent_t = modulus
            state.s2_epsmin_t = minimum
            state.s2_epsmax_t = maximum
            state.s2_epspl_t = plastic_strain
            state.s2_epss0_t = intersection_strain
            state.s2_sigs0_t = intersection_stress
            state.s2_epsr_t = reverse_strain
            state.s2_sigr_t = reverse_stress
            state.s2_kon_t = 3
            return
        maximum = tensile_strain
        minimum = -compressive_strain
        if increment < 0.0:
            branch = 2
            intersection_strain = minimum
            intersection_stress = -compressive_yield
            plastic_strain = minimum
        else:
            branch = 1
            intersection_strain = maximum
            intersection_stress = tensile_yield
            plastic_strain = maximum

    if branch == 2 and increment > 0.0:
        branch = 1
        reverse_strain = committed_strain
        reverse_stress = committed_stress
        minimum = min(committed_strain, minimum)
        var shift = 1.0 + definition.p9 * pow(
            (maximum - minimum) / (2.0 * (definition.p10 * tensile_strain)), 0.8
        )
        intersection_strain = (
            tensile_yield * shift
            - hardening * tensile_strain * shift
            - reverse_stress
            + modulus * reverse_strain
        ) / (modulus - hardening)
        intersection_stress = tensile_yield * shift + hardening * (
            intersection_strain - tensile_strain * shift
        )
        plastic_strain = maximum
    elif branch == 1 and increment < 0.0:
        branch = 2
        reverse_strain = committed_strain
        reverse_stress = committed_stress
        maximum = max(committed_strain, maximum)
        var shift = 1.0 + definition.p7 * pow(
            (maximum - minimum) / (2.0 * (definition.p8 * compressive_strain)), 0.8
        )
        intersection_strain = (
            -compressive_yield * shift
            + hardening * compressive_strain * shift
            - reverse_stress
            + modulus * reverse_strain
        ) / (modulus - hardening)
        intersection_stress = -compressive_yield * shift + hardening * (
            intersection_strain + compressive_strain * shift
        )
        plastic_strain = minimum

    var stress = 0.0
    var tangent = 0.0
    if branch != 4:
        var property_strain = compressive_strain if increment < 0.0 else tensile_strain
        var xi = abs((plastic_strain - intersection_strain) / property_strain)
        var exponent = definition.p4 * (1.0 - definition.p5 * xi / (definition.p6 + xi))
        var normalized = (strain - reverse_strain) / (intersection_strain - reverse_strain)
        var power = 1.0 + pow(abs(normalized), exponent)
        var smooth = pow(power, 1.0 / exponent)
        stress = (ratio * normalized + (1.0 - ratio) * normalized / smooth) * (
            intersection_stress - reverse_stress
        ) + reverse_stress
        tangent = (
            (ratio + (1.0 - ratio) / (power * smooth))
            * (intersection_stress - reverse_stress)
            / (intersection_strain - reverse_strain)
        )
        ref fracture = definition.parameters.value()[]
        trial.accumulate_damage(stress, fracture[0], fracture[1], fracture[2], fracture[3])
        if trial.damage >= fracture[3]:
            branch = 4
            trial.opening = True
            trial.compression_yield = (
                -compressive_yield
                + hardening * compressive_strain
                - committed_stress
                + modulus * committed_strain
            ) / (modulus - hardening)
            trial.compression_force = -compressive_yield + hardening * (
                trial.compression_yield + compressive_strain
            )
            trial.unloading_zero = committed_strain - committed_stress / modulus
            trial.contact_strain = 2.0 * trial.unloading_zero - trial.compression_yield
            trial.opening_limit = trial.contact_strain
            reverse_strain = trial.opening_limit
            reverse_stress = 0.0
            trial.in_contact = True
            stress = 0.0
            tangent = 0.0
    elif strain >= trial.contact_strain:
        trial.opening = increment <= 0.0
        trial.in_contact = False
    else:
        if not trial.in_contact:
            trial.in_contact = True
            trial.opening = False
        if not trial.opening and increment > 0.0:
            trial.opening = True
            if previous_trial_stress < 0.7 * trial.compression_force:
                trial.unloading_zero = committed_strain - committed_stress / modulus
                intersection_stress = 0.0
                trial.compression_yield = (
                    -compressive_yield
                    + hardening * compressive_strain
                    + modulus * trial.unloading_zero
                ) / (modulus - hardening)
                trial.compression_force = -compressive_yield + hardening * (
                    trial.compression_yield + compressive_strain
                )
                trial.opening_limit = 2.0 * trial.unloading_zero - trial.compression_yield
        elif trial.opening and increment < 0.0:
            trial.opening = False

        var distance = trial.compression_yield - trial.unloading_zero
        var transition = (
            trial.opening or strain >= (trial.unloading_zero + trial.compression_yield) / 2.0
        )
        var normalized = (
            strain - (trial.compression_yield if transition else trial.unloading_zero)
        ) / distance
        var power = 1.0 + pow(abs(normalized), 14.0)
        var smooth = pow(power, 1.0 / 14.0)
        if transition:
            if strain <= trial.opening_limit:
                stress = trial.compression_force * (normalized / smooth + 1.0)
                tangent = trial.compression_force / distance * (1.0 / (power * smooth))
        else:
            stress = (
                ratio * normalized + (1.0 - ratio) * normalized / smooth
            ) * trial.compression_force
            tangent = (
                (ratio + (1.0 - ratio) / (power * smooth)) * trial.compression_force / distance
            )

    state.s2_epsmin_t = minimum
    state.s2_epsmax_t = maximum
    state.s2_epspl_t = plastic_strain
    state.s2_epss0_t = intersection_strain
    state.s2_sigs0_t = intersection_stress
    state.s2_epsr_t = reverse_strain
    state.s2_sigr_t = reverse_stress
    state.s2_kon_t = branch
    state.sig_t = stress
    state.tangent_t = tangent
