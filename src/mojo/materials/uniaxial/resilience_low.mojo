from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from materials.uniaxial.resilience_hr import ResiliencePoint
from std.math import abs, min, max


struct ResilienceLowHistory(ImplicitlyCopyable):
    var mode: Int
    var unloading_from: Int
    var extreme: Float64
    var unloading_stiffness: Float64
    var recovery_stiffness: Float64
    var from_positive_loading: ResiliencePoint
    var from_negative_loading: ResiliencePoint
    var from_positive_degradation: ResiliencePoint
    var from_negative_degradation: ResiliencePoint
    var from_negative_recovery: ResiliencePoint
    var from_positive_recovery: ResiliencePoint

    def __init__(out self, peak_strain: Float64, peak_stress: Float64):
        self.mode = 1
        self.unloading_from = 0
        self.extreme = 0.0
        self.unloading_stiffness = 0.0
        self.recovery_stiffness = 0.0
        self.from_positive_loading = ResiliencePoint(0.0, 0.0)
        self.from_negative_loading = ResiliencePoint(0.0, 0.0)
        self.from_positive_degradation = ResiliencePoint(peak_strain, peak_stress)
        self.from_negative_degradation = ResiliencePoint(-peak_strain, -peak_stress)
        self.from_negative_recovery = ResiliencePoint(0.0, 0.0)
        self.from_positive_recovery = ResiliencePoint(0.0, 0.0)

    def update_stiffness(
        mut self,
        peak_strain: Float64,
        peak_stress: Float64,
        elastic: Float64,
        degradation: Float64,
        beyond_residual: Bool,
        unloading: Bool,
    ):
        var half_force = 0.5 * peak_stress
        var denominator = self.extreme - half_force / elastic
        var drop = degradation * (self.extreme - peak_strain)
        self.recovery_stiffness = (
            0.05 * peak_stress if beyond_residual else half_force - drop
        ) / denominator
        if self.recovery_stiffness < 0.0:
            self.recovery_stiffness = 0.05 * peak_stress / denominator
        self.unloading_stiffness = (1.25 * peak_stress - drop) / (
            half_force / elastic - 0.25 * peak_stress / self.recovery_stiffness + self.extreme
        )
        if unloading and (self.unloading_stiffness > elastic or self.unloading_stiffness < 0.0):
            self.unloading_stiffness = elastic


def resilience_low_set_trial(
    mat: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var delta = strain - state.eps_c
    var previous = ResiliencePoint(state.eps_c, state.sig_c)
    ref history = state.resilience_low[1]
    # OpenSees retains the reversal points and stiffnesses from the previous trial.
    history.mode = state.resilience_low[0].mode
    history.unloading_from = state.resilience_low[0].unloading_from
    history.extreme = state.resilience_low[0].extreme
    state.eps_t = strain
    state.sig_t = state.sig_c
    state.tangent_t = state.tangent_c
    if abs(delta) >= 1.0e-14:
        _low_response(mat, history, previous, strain, delta >= 0.0, state.sig_t)

    var yield_stress = mat.p0
    var yield_strain = yield_stress / mat.p3
    var mode = history.mode
    if mode == 1:
        state.tangent_t = mat.p3
    elif mode == 2 or mode == 4:
        state.tangent_t = (mat.p2 - yield_stress) / (mat.p1 - yield_strain)
    elif mode == 3:
        var reversal = history.from_positive_loading
        state.tangent_t = (reversal.stress + yield_stress) / (reversal.strain + yield_strain)
    elif mode == 5:
        var reversal = history.from_negative_loading
        state.tangent_t = (reversal.stress - yield_stress) / (reversal.strain - yield_strain)
    elif mode == 6 or mode == 11:
        var direction = 1.0 if mode == 6 else -1.0
        if direction * state.sig_t >= 0.55 * mat.p2:
            state.tangent_t = -mat.p4
        else:
            state.sig_t = 0.0
    elif mode == 7 or mode == 9:
        state.tangent_t = history.unloading_stiffness
    else:
        state.tangent_t = history.recovery_stiffness


def _low_response(
    mat: UniMaterialDefinition,
    mut history: ResilienceLowHistory,
    previous: ResiliencePoint,
    strain: Float64,
    ascending: Bool,
    mut stress: Float64,
):
    var yield_stress = mat.p0
    var peak_strain = mat.p1
    var peak_stress = mat.p2
    var elastic = mat.p3
    var degradation = mat.p4
    var yield_strain = yield_stress / elastic
    var hardening = (peak_stress - yield_stress) / (peak_strain - yield_strain)
    var positive_degradation = -degradation * (strain - peak_strain) + peak_stress
    var negative_degradation = -degradation * (strain + peak_strain) - peak_stress
    var mode = history.mode
    if mode == 1:
        if ascending and strain > yield_strain:
            history.mode = 2
        elif not ascending and strain < -yield_strain:
            history.mode = 4
        else:
            stress = elastic * strain
    elif mode == 2:
        if not ascending:
            history.from_positive_loading = previous
            history.mode = 3
        elif strain > peak_strain:
            history.mode = 6
        else:
            stress = hardening * (strain - yield_strain) + yield_stress
    elif mode == 3:
        var reversal = history.from_positive_loading
        if ascending and strain > reversal.strain:
            history.mode = 2
        elif not ascending and strain < -yield_strain:
            history.mode = 4
        else:
            var stiffness = (reversal.stress + yield_stress) / (reversal.strain + yield_strain)
            stress = reversal.at(strain, stiffness)
    elif mode == 4:
        if ascending:
            history.from_negative_loading = previous
            history.mode = 5
        elif strain < -peak_strain:
            history.mode = 11
        else:
            stress = hardening * (strain + peak_strain) - peak_stress
    elif mode == 5:
        var reversal = history.from_negative_loading
        if ascending and strain > yield_strain:
            history.mode = 2
        elif not ascending and strain < reversal.strain:
            history.mode = 4
        else:
            var stiffness = (reversal.stress - yield_stress) / (reversal.strain - yield_strain)
            stress = stiffness * (strain - yield_strain) + yield_stress
    elif mode == 6:
        if ascending:
            stress = max(positive_degradation, 0.55 * peak_stress)
            history.extreme = max(strain, history.extreme)
        else:
            history.from_positive_degradation = previous
            history.unloading_from = 6
            history.mode = 7
    elif mode == 11:
        if ascending:
            history.from_negative_degradation = previous
            history.unloading_from = 11
            history.mode = 9
        else:
            stress = min(negative_degradation, -0.55 * peak_stress)
            history.extreme = max(abs(strain), history.extreme)
    else:
        _low_pinching(mat, history, previous, strain, ascending, stress)
        return
    if history.mode != mode:
        _low_response(mat, history, previous, strain, ascending, stress)


def _low_pinching(
    mat: UniMaterialDefinition,
    mut history: ResilienceLowHistory,
    previous: ResiliencePoint,
    strain: Float64,
    ascending: Bool,
    mut stress: Float64,
):
    var peak_strain = mat.p1
    var peak_stress = mat.p2
    var elastic = mat.p3
    var degradation = mat.p4
    var mode = history.mode
    var positive = mode == 7 or mode == 10
    var direction = 1.0 if positive else -1.0
    var unloading = mode == 7 or mode == 9
    if mode == 8 and ascending:
        history.from_negative_recovery = previous
        history.unloading_from = 8
        history.mode = 7
    elif mode == 10 and not ascending:
        history.from_positive_recovery = previous
        history.unloading_from = 10
        history.mode = 9
    else:
        var residual_strain = 0.45 * peak_stress / degradation + peak_strain
        history.update_stiffness(
            peak_strain,
            peak_stress,
            elastic,
            degradation,
            direction * strain > residual_strain,
            unloading,
        )
        var half_force = 0.5 * peak_stress
        var shift = half_force / elastic
        var recovery = direction * (
            history.recovery_stiffness * (direction * strain - shift) + half_force
        )
        var opposite_recovery = direction * (
            history.recovery_stiffness * (direction * strain + shift) - half_force
        )
        var on_loading = ascending == positive
        var degradation_mode = 6 if positive else 11
        var recovery_mode = 10 if positive else 8
        var opposite_recovery_mode = 8 if positive else 10
        if not unloading:
            stress = recovery
            var envelope = direction * (
                -degradation * (direction * strain - peak_strain) + peak_stress
            )
            if direction * strain > peak_strain and direction * (stress - envelope) > 0.0:
                history.mode = degradation_mode
        else:
            ref peak = (
                history.from_positive_degradation if positive else history.from_negative_degradation
            )
            if history.unloading_from == degradation_mode:
                stress = peak.at(strain, history.unloading_stiffness)
                if on_loading and direction * (strain - peak.strain) > 0.0:
                    history.mode = degradation_mode
                elif not on_loading and direction * (stress - opposite_recovery) < 0.0:
                    history.mode = opposite_recovery_mode
            else:
                var reversal = (
                    history.from_negative_recovery if positive else history.from_positive_recovery
                )
                stress = reversal.at(strain, history.unloading_stiffness)
                if on_loading:
                    if direction * (stress - recovery) > 0.0:
                        history.mode = recovery_mode
                        _low_response(mat, history, previous, strain, ascending, stress)
                    # Recheck the degradation envelope after the recovery transition.
                    peak.stress = direction * max(
                        -degradation * (direction * peak.strain - peak_strain) + peak_stress,
                        0.55 * peak_stress,
                    )
                    if (
                        direction * (strain - peak.strain) > 0.0
                        or direction * (stress - peak.stress) > 0.0
                    ):
                        history.mode = degradation_mode
                        _low_response(mat, history, previous, strain, ascending, stress)
                    return
                elif direction * (strain - reversal.strain) < 0.0:
                    history.mode = opposite_recovery_mode
    if history.mode != mode:
        _low_response(mat, history, previous, strain, ascending, stress)
