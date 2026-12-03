from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


@fieldwise_init
struct HardeningTrial[width: Int](ImplicitlyCopyable, Movable):
    var strain: SIMD[DType.float64, Self.width]
    var stress: SIMD[DType.float64, Self.width]
    var tangent: SIMD[DType.float64, Self.width]
    var plastic_strain: SIMD[DType.float64, Self.width]
    var accumulated_plastic_strain: SIMD[DType.float64, Self.width]

    @always_inline
    def evaluate(
        self,
        strain: SIMD[DType.float64, Self.width],
        committed_plastic_strain: SIMD[DType.float64, Self.width],
        committed_accumulated_plastic_strain: SIMD[DType.float64, Self.width],
        modulus: Float64,
        yield_stress: Float64,
        isotropic: Float64,
        kinematic: Float64,
    ) -> Self:
        comptime epsilon = 2.220446049250313e-16
        var delta = self.strain - strain
        var change = delta.lt(0.0).select(-delta, delta).ge(epsilon)
        if all(~change):
            return self

        var elastic_modulus = SIMD[DType.float64, Self.width](modulus)
        var elastic_stress = elastic_modulus * (strain - committed_plastic_strain)
        var relative_stress = elastic_stress - kinematic * committed_plastic_strain
        var stress_magnitude = relative_stress.lt(0.0).select(-relative_stress, relative_stress)
        var yield_excess = stress_magnitude - (
            yield_stress + isotropic * committed_accumulated_plastic_strain
        )
        var plastic = change & yield_excess.gt(-epsilon * modulus)
        var stress = change.select(elastic_stress, self.stress)
        var tangent = change.select(elastic_modulus, self.tangent)
        var plastic_strain = self.plastic_strain
        var accumulated_plastic_strain = self.accumulated_plastic_strain
        if not all(~plastic):
            # OpenSees accepts eta but leaves it out of the return mapping.
            var increment = yield_excess / (modulus + isotropic + kinematic)
            var direction = relative_stress.lt(0.0).select(
                SIMD[DType.float64, Self.width](-1.0), SIMD[DType.float64, Self.width](1.0)
            )
            stress = plastic.select(elastic_stress - increment * modulus * direction, stress)
            tangent = plastic.select(
                SIMD[DType.float64, Self.width](
                    modulus * (kinematic + isotropic) / (modulus + kinematic + isotropic)
                ),
                tangent,
            )
            plastic_strain = plastic.select(
                committed_plastic_strain + increment * direction, plastic_strain
            )
            accumulated_plastic_strain = plastic.select(
                committed_accumulated_plastic_strain + increment, accumulated_plastic_strain
            )
        return Self(
            change.select(strain, self.strain),
            stress,
            tangent,
            plastic_strain,
            accumulated_plastic_strain,
        )


def drain_hardening_set_trial(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    var modulus = mat_def.p0
    var stress = modulus * (strain - state.eps_p_c)
    # DRAIN's RESP00 stores the back stress independently of plastic strain.
    var relative = stress - state.unload_slope_c
    var excess = abs(relative) - (mat_def.p1 + mat_def.p2 * state.alpha_c)
    state.eps_t = strain
    state.tangent_t = modulus
    state.eps_p_t = state.eps_p_c
    state.alpha_t = state.alpha_c
    state.unload_slope_t = state.unload_slope_c
    if excess > 0.0:
        var denominator = modulus + mat_def.p2 + mat_def.p3
        var increment = excess / denominator
        var direction = -1.0 if relative <= 0.0 else 1.0
        stress -= increment * modulus * direction
        state.eps_p_t += increment * direction
        state.unload_slope_t += increment * mat_def.p3 * direction
        state.alpha_t += increment
        state.tangent_t = modulus * (mat_def.p3 + mat_def.p2) / denominator
    state.sig_t = stress


def hardening_set_trial(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    # Alpha stores the accumulated plastic strain for Hardening.
    var trial = HardeningTrial[1](
        state.eps_t, state.sig_t, state.tangent_t, state.eps_p_t, state.alpha_t
    ).evaluate(strain, state.eps_p_c, state.alpha_c, mat_def.p0, mat_def.p1, mat_def.p2, mat_def.p3)
    state.eps_t = trial.strain
    state.sig_t = trial.stress
    state.tangent_t = trial.tangent
    state.eps_p_t = trial.plastic_strain
    state.alpha_t = trial.accumulated_plastic_strain
