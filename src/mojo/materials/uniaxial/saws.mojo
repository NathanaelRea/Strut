from std.ffi import external_call
from std.math import exp

from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


@fieldwise_init
struct SAWSHistory(ImplicitlyCopyable):
    var path: Int
    var previous_path: Int
    var positive_yield: Int
    var negative_yield: Int
    var previous_displacement: Float64
    var positive_unload_displacement: Float64
    var positive_unload_force: Float64
    var negative_unload_displacement: Float64
    var negative_unload_force: Float64
    var positive_reload_displacement: Float64
    var positive_reload_force: Float64
    var negative_reload_displacement: Float64
    var negative_reload_force: Float64
    var reload_stiffness: Float64

    def __init__(out self):
        self.path = 1
        self.previous_path = 1
        self.positive_yield = 0
        self.negative_yield = 0
        self.previous_displacement = 0.0
        self.positive_unload_displacement = 0.0
        self.positive_unload_force = 0.0
        self.negative_unload_displacement = 0.0
        self.negative_unload_force = 0.0
        self.positive_reload_displacement = 0.0
        self.positive_reload_force = 0.0
        self.negative_reload_displacement = 0.0
        self.negative_reload_force = 0.0
        self.reload_stiffness = 0.0


def _pow(base: Float64, exponent: Float64) -> Float64:
    return external_call["pow", Float64](base, exponent)


def saws_trial(
    definition: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    state.eps_t = strain
    state.saws[1] = state.saws[0]
    ref trial = state.saws[1]
    var initial_stiffness = definition.p0
    ref properties = definition.parameters.value()[]
    var reference_force = properties[0]
    var pinching_force = properties[1]
    var peak_displacement = properties[2]
    var hardening_ratio = properties[3]
    var softening_ratio = properties[4]
    var unloading_ratio = properties[5]
    var pinching_ratio = properties[6]
    var reload_exponent = properties[7]
    var reload_displacement_factor = properties[8]
    var zero_backbone_displacement: Float64
    var softening_pinching_intersection: Float64
    var negative_unloading_intersection: Float64
    var positive_unloading_intersection: Float64
    var backbone_pinching_intersection = 0.0
    var reload_intersection: Float64
    var softening_intersection: Float64
    var unloading_intersection: Float64
    var elastic_limit: Float64
    var lower_displacement: Float64
    var upper_displacement: Float64
    var factor_3: Float64
    var previous_force: Float64
    var unloading_zero: Float64
    var restart_search: Int
    var transitions = 0
    var factor_1 = reference_force + (hardening_ratio * initial_stiffness * peak_displacement)
    var factor_2 = 1.0 - exp(-initial_stiffness * peak_displacement / reference_force)
    var peak_force = factor_1 * factor_2
    var pinching_failure = (
        peak_force + pinching_force - (softening_ratio * initial_stiffness * peak_displacement)
    ) / (initial_stiffness * (pinching_ratio - softening_ratio))
    var failure_displacement = pinching_failure
    var backbone_failure = peak_displacement - (peak_force / (softening_ratio * initial_stiffness))
    if backbone_failure < pinching_failure:
        failure_displacement = backbone_failure
    if abs(strain) >= failure_displacement or trial.path == 0:
        state.sig_t = 1.0e-8 * strain
        state.tangent_t = 1.0e-8
        trial.path = 0
        return
    var lower_guess = 0.0
    var upper_guess = 2.0 * peak_displacement
    var tolerance = 1e-6
    var residual = tolerance + 1.0
    while abs(residual) > tolerance:
        backbone_pinching_intersection = (lower_guess + upper_guess) / 2.0
        factor_1 = reference_force + (
            hardening_ratio * initial_stiffness * abs(backbone_pinching_intersection)
        )
        factor_2 = 1.0 - exp(
            -initial_stiffness * abs(backbone_pinching_intersection) / reference_force
        )
        factor_3 = pinching_force + (
            pinching_ratio * initial_stiffness * backbone_pinching_intersection
        )
        residual = (factor_1 * factor_2) - factor_3
        if residual >= 0.0:
            upper_guess = backbone_pinching_intersection
        else:
            lower_guess = backbone_pinching_intersection
    backbone_pinching_intersection = abs(backbone_pinching_intersection)
    if trial.path == 5:
        backbone_pinching_intersection = -backbone_pinching_intersection
    var yield_displacement = reference_force / initial_stiffness
    # The source gives up after ten branch transitions.
    while True:
        restart_search = 0
        transitions = transitions + 1
        if transitions > 10:
            return
        # Exponential backbone before pinching.
        if trial.path == 1 and restart_search == 0:
            elastic_limit = 1.05 * abs(backbone_pinching_intersection)
            if (strain >= 0.0) and (strain <= elastic_limit):
                factor_1 = reference_force + (hardening_ratio * initial_stiffness * abs(strain))
                factor_2 = 1.0 - exp(-initial_stiffness * abs(strain) / reference_force)
                factor_3 = 1 - factor_2
                state.sig_t = factor_1 * factor_2
                state.tangent_t = (factor_1 * (initial_stiffness / reference_force) * factor_3) + (
                    hardening_ratio * initial_stiffness * factor_2
                )
                trial.previous_displacement = strain
                return
            elif (strain < 0.0) and (strain >= (-elastic_limit)):
                factor_1 = reference_force + (hardening_ratio * initial_stiffness * abs(strain))
                factor_2 = 1.0 - exp(-initial_stiffness * abs(strain) / reference_force)
                factor_3 = 1 - factor_2
                state.sig_t = -factor_1 * factor_2
                state.tangent_t = (factor_1 * (initial_stiffness / reference_force) * factor_3) + (
                    hardening_ratio * initial_stiffness * factor_2
                )
                trial.previous_displacement = strain
                return
            else:
                trial.path = 2
                trial.previous_path = 1
        # Post-yield exponential backbone.
        if trial.path == 2 and restart_search == 0:
            if abs(strain) <= peak_displacement:
                if abs(strain) >= abs(trial.previous_displacement):
                    factor_1 = reference_force + (hardening_ratio * initial_stiffness * abs(strain))
                    factor_2 = 1.0 - exp(-initial_stiffness * abs(strain) / reference_force)
                    factor_3 = 1 - factor_2
                    if strain >= 0.0:
                        state.sig_t = factor_1 * factor_2
                        trial.positive_yield = 1
                        trial.positive_unload_displacement = strain
                        trial.positive_unload_force = state.sig_t
                        trial.positive_reload_displacement = (
                            reload_displacement_factor * trial.positive_unload_displacement
                        )
                        factor_1 = reference_force + (
                            hardening_ratio * initial_stiffness * trial.positive_reload_displacement
                        )
                        factor_2 = 1.0 - exp(
                            -initial_stiffness
                            * trial.positive_reload_displacement
                            / reference_force
                        )
                        trial.positive_reload_force = factor_1 * factor_2
                        if trial.positive_reload_force > peak_force:
                            trial.positive_reload_force = peak_force
                    else:
                        state.sig_t = -factor_1 * factor_2
                        trial.negative_yield = 1
                        trial.negative_unload_displacement = strain
                        trial.negative_unload_force = state.sig_t
                        trial.negative_reload_displacement = (
                            reload_displacement_factor * trial.negative_unload_displacement
                        )
                        factor_1 = reference_force + (
                            hardening_ratio
                            * initial_stiffness
                            * abs(trial.negative_reload_displacement)
                        )
                        factor_2 = 1.0 - exp(
                            -initial_stiffness
                            * abs(trial.negative_reload_displacement)
                            / reference_force
                        )
                        trial.negative_reload_force = -factor_1 * factor_2
                        if trial.negative_reload_force < (-peak_force):
                            trial.negative_reload_force = -peak_force
                    state.tangent_t = (
                        factor_1 * (initial_stiffness / reference_force) * factor_3
                    ) + (hardening_ratio * initial_stiffness * factor_2)
                    trial.previous_displacement = strain
                    trial.previous_path = 2
                    return
                else:
                    trial.path = 4
            else:
                trial.path = 3
        # Softening backbone.
        if trial.path == 3 and restart_search == 0:
            softening_pinching_intersection = (
                (peak_force + pinching_force)
                - (softening_ratio * initial_stiffness * peak_displacement)
            ) / (initial_stiffness * (pinching_ratio - softening_ratio))
            if strain > softening_pinching_intersection:
                if abs(strain) >= abs(trial.previous_displacement):
                    state.sig_t = peak_force + (
                        softening_ratio * initial_stiffness * (strain - peak_displacement)
                    )
                    state.tangent_t = softening_ratio * initial_stiffness
                    trial.previous_displacement = strain
                    trial.positive_unload_displacement = strain
                    trial.positive_unload_force = state.sig_t
                    trial.positive_reload_displacement = (
                        reload_displacement_factor * trial.positive_unload_displacement
                    )
                    trial.positive_reload_force = peak_force + (
                        softening_ratio
                        * initial_stiffness
                        * (trial.positive_reload_displacement - peak_displacement)
                    )
                    trial.path = 3
                    trial.previous_path = 3
                    return
                else:
                    trial.path = 4
                    trial.previous_path = 3
                    restart_search = 1
            elif strain < -softening_pinching_intersection:
                if abs(strain) >= abs(trial.previous_displacement):
                    state.sig_t = -peak_force + (
                        softening_ratio * initial_stiffness * (strain + peak_displacement)
                    )
                    state.tangent_t = softening_ratio * initial_stiffness
                    trial.previous_displacement = strain
                    trial.negative_unload_displacement = strain
                    trial.negative_unload_force = state.sig_t
                    trial.negative_reload_displacement = (
                        reload_displacement_factor * trial.negative_unload_displacement
                    )
                    trial.negative_reload_force = -peak_force + (
                        softening_ratio
                        * initial_stiffness
                        * (trial.negative_reload_displacement + peak_displacement)
                    )
                    trial.path = 3
                    trial.previous_path = 3
                    return
                else:
                    trial.path = 4
                    trial.previous_path = 3
                    restart_search = 1
            if abs(strain) >= abs(trial.previous_displacement) and restart_search == 0:
                if strain > 0.0:
                    zero_backbone_displacement = peak_displacement - (
                        peak_force / (softening_ratio * initial_stiffness)
                    )
                    if strain >= zero_backbone_displacement:
                        trial.path = 3
                        trial.previous_path = 3
                        state.sig_t = 1.0e-8 * strain
                        state.tangent_t = 1.0e-8
                        return
                    trial.positive_yield = 1
                    state.sig_t = peak_force + (
                        softening_ratio * initial_stiffness * (strain - peak_displacement)
                    )
                    state.tangent_t = softening_ratio * initial_stiffness
                    trial.previous_displacement = strain
                    trial.positive_unload_displacement = strain
                    trial.positive_unload_force = state.sig_t
                    trial.positive_reload_displacement = (
                        reload_displacement_factor * trial.positive_unload_displacement
                    )
                    trial.positive_reload_force = peak_force + (
                        softening_ratio
                        * initial_stiffness
                        * (trial.positive_reload_displacement - peak_displacement)
                    )
                    trial.previous_path = 3
                    return
                elif strain < 0.0 and restart_search == 0:
                    zero_backbone_displacement = (
                        peak_force / (softening_ratio * initial_stiffness)
                    ) - peak_displacement
                    if strain <= zero_backbone_displacement:
                        trial.path = 3
                        state.sig_t = 1.0e-8 * strain
                        state.tangent_t = 1.0e-8
                        return
                    trial.negative_yield = 1
                    state.sig_t = -peak_force + (
                        softening_ratio * initial_stiffness * (strain + peak_displacement)
                    )
                    state.tangent_t = softening_ratio * initial_stiffness
                    trial.previous_displacement = strain
                    trial.negative_unload_displacement = strain
                    trial.negative_unload_force = state.sig_t
                    trial.negative_reload_displacement = (
                        reload_displacement_factor * trial.negative_unload_displacement
                    )
                    trial.negative_reload_force = -peak_force + (
                        softening_ratio
                        * initial_stiffness
                        * (trial.negative_reload_displacement + peak_displacement)
                    )
                    trial.previous_path = 3
                    return
            elif restart_search == 0:
                trial.path = 4
        # Unloading from the backbone.
        if trial.path == 4 and restart_search == 0:
            if (trial.previous_displacement < 0.0) and (strain >= 0.0):
                trial.previous_path = 4
                trial.path = 13
                restart_search = 1
            if (trial.previous_displacement > 0.0) and (strain <= 0.0) and restart_search == 0:
                trial.previous_path = 4
                trial.path = 14
                restart_search = 1
            if strain >= 0.0 and restart_search == 0:
                unloading_zero = trial.positive_unload_displacement - (
                    trial.positive_unload_force / (unloading_ratio * initial_stiffness)
                )
                positive_unloading_intersection = (
                    pinching_force - (unloading_ratio * initial_stiffness * unloading_zero)
                ) / (initial_stiffness * (pinching_ratio - unloading_ratio))
                if strain >= positive_unloading_intersection:
                    state.sig_t = unloading_ratio * initial_stiffness * (strain - unloading_zero)
                    if state.sig_t > trial.positive_unload_force:
                        trial.previous_path = 4
                        trial.path = 2

                    state.tangent_t = unloading_ratio * initial_stiffness
                    trial.previous_displacement = strain
                    return
                else:
                    trial.path = 5
            elif restart_search == 0:
                unloading_zero = trial.negative_unload_displacement - (
                    trial.negative_unload_force / (unloading_ratio * initial_stiffness)
                )
                negative_unloading_intersection = (
                    -pinching_force - (unloading_ratio * initial_stiffness * unloading_zero)
                ) / (initial_stiffness * (pinching_ratio - unloading_ratio))
                if strain <= negative_unloading_intersection:
                    state.sig_t = unloading_ratio * initial_stiffness * (strain - unloading_zero)
                    if state.sig_t < trial.negative_unload_force:
                        trial.previous_path = 4
                        trial.path = 2

                    state.tangent_t = unloading_ratio * initial_stiffness
                    trial.previous_displacement = strain
                    return
                else:
                    trial.path = 7
        # Negative pinching branch.
        if trial.path == 5 and restart_search == 0:
            backbone_pinching_intersection = -abs(backbone_pinching_intersection)
            softening_intersection = (
                -peak_force
                - pinching_force
                + (softening_ratio * initial_stiffness * peak_displacement)
            ) / (initial_stiffness * (pinching_ratio - softening_ratio))
            if strain <= softening_intersection:
                trial.path = 3
                trial.previous_path = 5
                restart_search = 1
            if (
                (trial.previous_path == 5)
                and (strain > trial.previous_displacement)
                and restart_search == 0
            ):
                trial.path = 9
            elif restart_search == 0:
                if trial.negative_yield == 1:
                    if trial.negative_reload_displacement != 0.0:
                        trial.reload_stiffness = initial_stiffness * _pow(
                            (yield_displacement / abs(trial.negative_reload_displacement)),
                            reload_exponent,
                        )
                else:
                    trial.reload_stiffness = initial_stiffness
                reload_intersection = (
                    -pinching_force
                    - trial.negative_reload_force
                    + (trial.reload_stiffness * trial.negative_reload_displacement)
                ) / (trial.reload_stiffness - (pinching_ratio * initial_stiffness))
                if strain >= backbone_pinching_intersection:
                    state.sig_t = -pinching_force + (pinching_ratio * initial_stiffness * strain)
                    state.tangent_t = pinching_ratio * initial_stiffness
                    trial.previous_displacement = strain
                    trial.previous_path = 5
                    return
                elif (strain < backbone_pinching_intersection) and (trial.negative_yield == 0):
                    trial.previous_path = 5
                    trial.path = 1
                    restart_search = 1
                elif (strain < backbone_pinching_intersection) and (strain >= reload_intersection):
                    state.sig_t = -pinching_force + (pinching_ratio * initial_stiffness * strain)
                    state.tangent_t = pinching_ratio * initial_stiffness
                    trial.previous_displacement = strain
                    trial.previous_path = 5
                    return
                else:
                    trial.path = 6
        # Negative reloading branch.
        if trial.path == 6 and restart_search == 0:
            if (trial.previous_path == 6) and (strain > trial.previous_displacement):
                trial.path = 11
            else:
                if strain >= trial.negative_reload_displacement:
                    state.sig_t = trial.negative_reload_force + (
                        trial.reload_stiffness * (strain - trial.negative_reload_displacement)
                    )
                    state.tangent_t = trial.reload_stiffness
                    trial.previous_displacement = strain
                    trial.previous_path = 6
                    return
                else:
                    trial.path = 2
                    restart_search = 1
        # Positive pinching branch.
        if trial.path == 7 and restart_search == 0:
            softening_intersection = (
                peak_force
                + pinching_force
                - (softening_ratio * initial_stiffness * peak_displacement)
            ) / (initial_stiffness * (pinching_ratio - softening_ratio))
            if strain >= softening_intersection:
                trial.previous_path = 7
                trial.path = 3
                restart_search = 1
            if (
                (trial.previous_path == 7)
                and (strain < trial.previous_displacement)
                and restart_search == 0
            ):
                trial.path = 10
            elif restart_search == 0:
                if trial.positive_yield == 1:
                    if trial.positive_reload_displacement != 0.0:
                        trial.reload_stiffness = initial_stiffness * _pow(
                            (yield_displacement / trial.positive_reload_displacement),
                            reload_exponent,
                        )
                else:
                    trial.reload_stiffness = initial_stiffness
                reload_intersection = (
                    pinching_force
                    - trial.positive_reload_force
                    + (trial.reload_stiffness * trial.positive_reload_displacement)
                ) / (trial.reload_stiffness - (pinching_ratio * initial_stiffness))
                if strain <= backbone_pinching_intersection:
                    state.sig_t = pinching_force + (pinching_ratio * initial_stiffness * strain)
                    state.tangent_t = pinching_ratio * initial_stiffness
                    trial.previous_displacement = strain
                    trial.previous_path = 7
                    return
                elif (strain > backbone_pinching_intersection) and (trial.positive_yield == 0):
                    trial.previous_path = 7
                    trial.path = 1
                    restart_search = 1
                elif (strain > backbone_pinching_intersection) and (strain <= reload_intersection):
                    state.sig_t = pinching_force + (pinching_ratio * initial_stiffness * strain)
                    state.tangent_t = pinching_ratio * initial_stiffness
                    trial.previous_displacement = strain
                    trial.previous_path = 7
                    return
                else:
                    trial.previous_path = 7
                    trial.path = 8
        # Positive reloading branch.
        if trial.path == 8 and restart_search == 0:
            if (trial.previous_path == 8) and (strain < trial.previous_displacement):
                trial.path = 12
            else:
                if strain <= trial.positive_reload_displacement:
                    state.sig_t = trial.positive_reload_force + (
                        trial.reload_stiffness * (strain - trial.positive_reload_displacement)
                    )
                    state.tangent_t = trial.reload_stiffness
                    trial.previous_displacement = strain
                    trial.previous_path = 8
                    return
                else:
                    trial.path = 2
                    restart_search = 1
        # Return across the negative pinching branch.
        if trial.path == 9 and restart_search == 0:
            previous_force = -pinching_force + (
                pinching_ratio * initial_stiffness * trial.previous_displacement
            )
            upper_displacement = (
                previous_force
                - pinching_force
                - (unloading_ratio * initial_stiffness * trial.previous_displacement)
            ) / (initial_stiffness * (pinching_ratio - unloading_ratio))
            lower_displacement = trial.previous_displacement
            if strain <= lower_displacement:
                trial.path = 5
                trial.previous_path = 9
                restart_search = 1
            elif (strain > lower_displacement) and (strain < upper_displacement):
                state.sig_t = previous_force + (
                    unloading_ratio * initial_stiffness * (strain - lower_displacement)
                )
                state.tangent_t = unloading_ratio * initial_stiffness
                return
            else:
                trial.path = 7
                trial.previous_path = 9
                restart_search = 1
        # Return between unloading branches.
        if trial.path == 10 and restart_search == 0:
            previous_force = pinching_force + (
                pinching_ratio * initial_stiffness * trial.previous_displacement
            )
            upper_displacement = (
                previous_force
                - pinching_force
                - (unloading_ratio * initial_stiffness * trial.previous_displacement)
            ) / (initial_stiffness * (pinching_ratio - unloading_ratio))
            lower_displacement = (
                previous_force
                + pinching_force
                - (unloading_ratio * initial_stiffness * trial.previous_displacement)
            ) / (initial_stiffness * (pinching_ratio - unloading_ratio))
            if strain <= lower_displacement:
                trial.path = 5
                trial.previous_path = 10
                restart_search = 1
            elif (strain > lower_displacement) and (strain < upper_displacement):
                state.sig_t = previous_force + (
                    unloading_ratio * initial_stiffness * (strain - upper_displacement)
                )
                state.tangent_t = unloading_ratio * initial_stiffness
                return
            else:
                trial.path = 7
                trial.previous_path = 10
                restart_search = 1
        # Unload from negative reloading.
        if trial.path == 11 and restart_search == 0:
            trial.reload_stiffness = initial_stiffness * _pow(
                (yield_displacement / abs(trial.negative_reload_displacement)), reload_exponent
            )
            reload_intersection = (
                -pinching_force
                - trial.negative_reload_force
                + (trial.reload_stiffness * trial.negative_reload_displacement)
            ) / (trial.reload_stiffness - (pinching_ratio * initial_stiffness))
            if (trial.previous_path == 4) and (strain <= reload_intersection):
                trial.path = 6
                trial.previous_path = 11
                restart_search = 1
            else:
                previous_force = trial.negative_reload_force + (
                    trial.reload_stiffness
                    * (trial.previous_displacement - trial.negative_reload_displacement)
                )
                lower_displacement = trial.previous_displacement
                upper_displacement = (
                    previous_force
                    - pinching_force
                    - (unloading_ratio * initial_stiffness * lower_displacement)
                ) / (initial_stiffness * (pinching_ratio - unloading_ratio))
                if strain <= lower_displacement:
                    if strain <= trial.negative_reload_displacement:
                        trial.path = 2
                    else:
                        trial.path = 6
                    trial.previous_path = 11
                    restart_search = 1
                elif (strain > lower_displacement) and (strain < upper_displacement):
                    state.sig_t = previous_force + (
                        unloading_ratio * initial_stiffness * (strain - lower_displacement)
                    )
                    state.tangent_t = unloading_ratio * initial_stiffness
                    return
                else:
                    trial.path = 7
                    trial.previous_path = 11
                    restart_search = 1
        # Unload from positive reloading.
        if trial.path == 12 and restart_search == 0:
            trial.reload_stiffness = initial_stiffness * _pow(
                (yield_displacement / trial.positive_reload_displacement), reload_exponent
            )
            reload_intersection = (
                pinching_force
                - trial.positive_reload_force
                + (trial.reload_stiffness * trial.positive_reload_displacement)
            ) / (trial.reload_stiffness - (pinching_ratio * initial_stiffness))
            if (trial.previous_path == 7) and (strain >= reload_intersection):
                trial.path = 8
                trial.previous_path = 12
                restart_search = 1
            else:
                previous_force = trial.positive_reload_force + (
                    trial.reload_stiffness
                    * (trial.previous_displacement - trial.positive_reload_displacement)
                )
                upper_displacement = trial.previous_displacement
                lower_displacement = (
                    previous_force
                    + pinching_force
                    - (unloading_ratio * initial_stiffness * upper_displacement)
                ) / (initial_stiffness * (pinching_ratio - unloading_ratio))
                if strain <= lower_displacement:
                    trial.path = 5
                    trial.previous_path = 12
                    restart_search = 1
                elif (strain > lower_displacement) and (strain < upper_displacement):
                    state.sig_t = previous_force + (
                        unloading_ratio * initial_stiffness * (strain - upper_displacement)
                    )
                    state.tangent_t = unloading_ratio * initial_stiffness
                    return
                else:
                    trial.path = 8
                    trial.previous_path = 12
                    restart_search = 1
        # Unload toward the negative pinching branch.
        if trial.path == 13 and restart_search == 0:
            unloading_zero = trial.negative_unload_displacement - (
                trial.negative_unload_force / (unloading_ratio * initial_stiffness)
            )
            unloading_intersection = (
                -pinching_force - (unloading_ratio * initial_stiffness * unloading_zero)
            ) / (initial_stiffness * (pinching_ratio - unloading_ratio))
            if strain < unloading_intersection:
                trial.previous_path = 13
                state.sig_t = unloading_ratio * initial_stiffness * (strain - unloading_zero)
                if state.sig_t < trial.negative_reload_force:
                    trial.path = 1

                state.tangent_t = unloading_ratio * initial_stiffness
                trial.previous_displacement = strain
                return
            else:
                trial.previous_path = 13
                trial.path = 7
                restart_search = 1
        # Unload toward the positive pinching branch.
        if trial.path == 14 and restart_search == 0:
            unloading_zero = trial.positive_unload_displacement - (
                trial.positive_unload_force / (unloading_ratio * initial_stiffness)
            )
            unloading_intersection = (
                pinching_force - (unloading_ratio * initial_stiffness * unloading_zero)
            ) / (initial_stiffness * (pinching_ratio - unloading_ratio))
            if strain > unloading_intersection:
                trial.previous_path = 14
                state.sig_t = unloading_ratio * initial_stiffness * (strain - unloading_zero)
                if state.sig_t > trial.positive_reload_force:
                    trial.path = 1

                state.tangent_t = unloading_ratio * initial_stiffness
                trial.previous_displacement = strain
                return
            else:
                trial.previous_path = 14
                trial.path = 5
