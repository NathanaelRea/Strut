from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState
from std.math import abs


@fieldwise_init
struct ResiliencePoint(ImplicitlyCopyable):
    var strain: Float64
    var stress: Float64

    def at(self, strain: Float64, tangent: Float64) -> Float64:
        return tangent * (strain - self.strain) + self.stress


@fieldwise_init
struct ResilienceHRHistory(ImplicitlyCopyable):
    var mode: Int
    var positive_loading_reversal: ResiliencePoint
    var negative_loading_reversal: ResiliencePoint
    var positive_peak: ResiliencePoint
    var negative_peak: ResiliencePoint
    var positive_crossing: Float64
    var negative_crossing: Float64
    var positive_target: Float64
    var negative_target: Float64
    var positive_branch_reversal: Float64
    var negative_branch_reversal: Float64
    var positive_unloading: ResiliencePoint
    var negative_unloading: ResiliencePoint

    def __init__(out self, peak_strain: Float64, peak_stress: Float64):
        self.mode = 0
        self.positive_loading_reversal = ResiliencePoint(0.0, 0.0)
        self.negative_loading_reversal = ResiliencePoint(0.0, 0.0)
        self.positive_peak = ResiliencePoint(peak_strain, peak_stress)
        self.negative_peak = ResiliencePoint(-peak_strain, -peak_stress)
        self.positive_crossing = 0.0
        self.negative_crossing = 0.0
        self.positive_target = 0.0
        self.negative_target = 0.0
        self.positive_branch_reversal = 0.0
        self.negative_branch_reversal = 0.0
        self.positive_unloading = ResiliencePoint(0.0, 0.0)
        self.negative_unloading = ResiliencePoint(0.0, 0.0)


def resilience_hr_set_trial(
    mat: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var delta = strain - state.eps_c
    var previous = ResiliencePoint(state.eps_c, state.sig_c)
    var ascending = delta > 0.0
    var yield_strain = mat.p0
    var yield_stress = mat.p1
    var peak_strain = mat.p2
    var peak_stress = mat.p3
    var elastic = mat.p4
    var degradation = mat.p5
    var recovery = mat.p6 * elastic
    var slope = (peak_stress - yield_stress) / (peak_strain - yield_strain)
    state.eps_t = strain
    state.sig_t = state.sig_c
    state.tangent_t = state.tangent_c

    ref history = state.resilience_hr[1]
    history.mode = state.resilience_hr[0].mode
    if abs(delta) < 1.0e-14:
        state.tangent_t = _hr_tangent(mat, history, state.tangent_t)
        return

    if history.mode == 0:
        if abs(strain) <= yield_strain:
            history.mode = 1
            state.sig_t = elastic * strain
        elif strain > yield_strain and strain <= peak_strain:
            history.mode = 2
            state.sig_t = slope * (strain - yield_strain) + yield_stress
        elif strain > peak_strain:
            history.mode = 6
            state.sig_t = -degradation * (strain - peak_strain) + peak_stress
        elif strain < -yield_strain and strain >= -peak_strain:
            history.mode = 4
            state.sig_t = slope * (strain + peak_strain) - peak_stress
        else:
            history.mode = 13
            state.sig_t = -degradation * (strain + peak_strain) - peak_stress
        state.tangent_t = _hr_tangent(mat, history, state.tangent_t)
        return

    while True:
        var mode = history.mode
        if mode == 1:
            if ascending and strain > yield_strain:
                history.mode = 2
            elif not ascending and strain < -yield_strain:
                history.mode = 4
            else:
                state.sig_t = elastic * strain
        elif mode == 2:
            if not ascending:
                history.positive_loading_reversal = previous
                history.mode = 3
            elif strain > peak_strain:
                history.mode = 6
            else:
                state.sig_t = slope * (strain - yield_strain) + yield_stress
        elif mode == 3:
            var reversal = history.positive_loading_reversal
            if ascending and strain > reversal.strain:
                history.mode = 2
            elif not ascending and strain < -yield_strain:
                history.mode = 4
            else:
                state.sig_t = reversal.at(strain, _hr_tangent(mat, history, 0.0))
        elif mode == 4:
            if ascending:
                history.negative_loading_reversal = previous
                history.mode = 5
            elif strain < -peak_strain:
                history.mode = 13
            else:
                state.sig_t = slope * (strain + peak_strain) - peak_stress
        elif mode == 5:
            if ascending and strain > yield_strain:
                history.mode = 2
            elif not ascending and strain < history.negative_loading_reversal.strain:
                history.mode = 4
            else:
                state.sig_t = (
                    _hr_tangent(mat, history, 0.0) * (strain - yield_strain) + yield_stress
                )
        elif mode == 6:
            if ascending:
                state.sig_t = -degradation * (strain - peak_strain) + peak_stress
            else:
                history.positive_peak = previous
                history.positive_unloading = previous
                history.mode = 7
        elif mode == 7:
            var reversal = history.positive_unloading
            if ascending:
                if reversal.strain >= history.positive_peak.strain:
                    if strain > history.positive_peak.strain:
                        history.mode = 6
                elif strain > history.positive_branch_reversal:
                    history.mode = 12
            else:
                history.negative_crossing = -reversal.stress / elastic + reversal.strain
                if strain <= history.negative_crossing:
                    history.mode = 8
            if history.mode == mode:
                state.sig_t = reversal.at(strain, elastic)
        elif mode == 8:
            if ascending and strain > history.negative_crossing:
                history.mode = 7
            elif not ascending:
                history.negative_target = -0.85 * peak_stress / recovery + history.negative_crossing
                if strain <= history.negative_target:
                    history.mode = 9
            if history.mode == mode:
                state.sig_t = recovery * (strain - history.negative_crossing)
        elif mode == 9:
            if ascending:
                history.negative_branch_reversal = previous.strain
                history.negative_unloading = previous
                history.mode = 10
            elif strain > history.negative_peak.strain:
                state.sig_t = history.negative_peak.at(strain, _hr_tangent(mat, history, 0.0))
            else:
                history.mode = 13
        elif mode == 10:
            var reversal = history.negative_unloading
            if ascending:
                history.positive_crossing = -reversal.stress / elastic + reversal.strain
                if strain > history.positive_crossing:
                    history.mode = 11
            elif reversal.strain <= history.negative_peak.strain:
                if strain < history.negative_peak.strain:
                    history.mode = 13
            elif strain < history.negative_branch_reversal:
                history.mode = 9
            if history.mode == mode:
                state.sig_t = reversal.at(strain, elastic)
        elif mode == 11:
            if ascending:
                history.positive_target = 0.85 * peak_stress / recovery + history.positive_crossing
                if strain > history.positive_target:
                    history.mode = 12
            elif strain <= history.positive_crossing:
                history.mode = 10
            if history.mode == mode:
                state.sig_t = recovery * (strain - history.positive_crossing)
        elif mode == 12:
            if not ascending:
                history.positive_branch_reversal = previous.strain
                history.positive_unloading = previous
                history.mode = 7
            elif strain > history.positive_peak.strain:
                history.mode = 6
            else:
                state.sig_t = history.positive_peak.at(strain, _hr_tangent(mat, history, 0.0))
        elif mode == 13:
            if ascending:
                history.negative_peak = previous
                history.negative_unloading = previous
                history.mode = 10
            else:
                state.sig_t = -degradation * (strain + peak_strain) - peak_stress
        if history.mode == mode:
            break

    state.tangent_t = _hr_tangent(mat, history, state.tangent_t)


def _hr_tangent(
    mat: UniMaterialDefinition, history: ResilienceHRHistory, previous: Float64
) -> Float64:
    var mode = history.mode
    if mode in [1, 7, 10]:
        return mat.p4
    if mode in [2, 4]:
        return (mat.p3 - mat.p1) / (mat.p2 - mat.p0)
    if mode == 3:
        var reversal = history.positive_loading_reversal
        return (reversal.stress + mat.p1) / (reversal.strain + mat.p0)
    if mode == 5:
        var reversal = history.negative_loading_reversal
        return (reversal.stress - mat.p1) / (reversal.strain - mat.p0)
    if mode in [6, 13]:
        return -mat.p5
    if mode in [8, 11]:
        return mat.p6 * mat.p4
    if mode == 9:
        var peak = history.negative_peak
        return (-0.85 * mat.p3 - peak.stress) / (history.negative_target - peak.strain)
    if mode == 12:
        var peak = history.positive_peak
        return (0.85 * mat.p3 - peak.stress) / (history.positive_target - peak.strain)
    return previous
