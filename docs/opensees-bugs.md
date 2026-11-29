# Possible OpenSees bugs

Strut matches the pinned OpenSees 3.8.0 behavior, including behavior that looks wrong, so step parity stays a usable check. This file is the one place to record that behavior. Line numbers refer to the source in `docs/agent-reference/OpenSees/SRC/`.

Each entry gives the source location, the effect, what Strut does, and where it shows up in tests. "Reproduced" means Strut copies the behavior. "Disabled" means the parity case is switched off and its `disabled_reason` has the measured difference.

## Bearings keep the plastic displacement of a rejected trial

- **Source:** `element/elastomericBearing/ElastomericBearingPlasticity2d.cpp:459–470` and `:375`. The same pattern is in `ElastomericBearingPlasticity3d.cpp:502–503`/`:402`, `frictionBearing/FlatSliderSimple2d.cpp:516`/`:384`, `FlatSliderSimple3d.cpp:568–569`/`:426`, `SingleFPSimple2d.cpp:549`/`:402`, `SingleFPSimple3d.cpp:608–609`/`:443`, `RJWatsonEQS2d.cpp:561`/`:418`, `RJWatsonEQS3d.cpp:630–631`/`:477`, and `FPBearingPTV.cpp:881–882`/`:550`.
- **Effect:** `update()` computes the trial force from the committed plastic displacement, `ubPlasticC`. Only the plastic branch writes the trial value, `ubPlastic`. The elastic branch ("no updates required") leaves it alone, and `revertToLastCommit()` does not reset it. Suppose one Newton or line-search trial yields and a later elastic trial in the same step converges. `commitState()` then copies the rejected trial's plastic displacement into `ubPlasticC`. The step's forces are right, but the elastic origin of the hysteresis loop moves. The shift lasts until the bearing yields again. The fix is `ubPlastic = ubPlasticC` in the elastic branch.
- **Strut:** reproduced in `src/mojo/elements/elastomeric_bearing_plasticity.mojo` and `src/mojo/elements/sliding_bearing.mojo`. `BearingHistory.commit()` in `src/mojo/elements/bearing_state.mojo` commits `internal` as is.
- **Tests:** the `strut_parity_elem_elastomeric_plasticity_*`, `_flat_slider_*`, `_single_fp_*`, and `_rj_watson_*` cases pass with the behavior reproduced.

## ASDShellQ4 does not update Rayleigh committed stiffness

- **Source:** `element/shell/ASDShellQ4.cpp:991–1021`. `commitState()` commits the sections and damping but never calls `Element::commitState()`.
- **Effect:** `betaKcomm` damping keeps using the stiffness stored by the `rayleigh` command, not the last committed tangent.
- **Strut:** uses the committed tangent.
- **Tests:** disabled, `strut_parity_elem_shell_asdshellq4_corot_beta_k_comm`. Resetting and reapplying Rayleigh after each OpenSees commit brings all 96 steps into strict parity.

## ShellNLDKGQ initial stiffness uses a transposed rotation

- **Source:** `element/shell/ShellNLDKGQ.cpp:942–962`. `getInitialStiff()` fills the global-to-local matrix with the basis vectors as columns. The residual and current tangent use rows, at `:1602–1622`.
- **Effect:** after cyclic loading, `betaKinit` damping is applied in the inverse frame.
- **Strut:** uses the consistent rotation.
- **Tests:** disabled, `strut_parity_elem_shell_nldkgq_nonlinear`. With the OpenSees matrix corrected, the two engines differ by at most 1.1e-11 in displacement.

## PressureDependMultiYield02 has no zero-increment guard on load reversal

- **Source:** `material/nD/soil/PressureDependMultiYield02.cpp:830–836` and `:2085–2097`.
- **Effect:** with a zero strain increment, such as a hold step, roundoff around 1e-16 can make `(trialStress - currentStress)` look like a load reversal. That resets the active yield surface to the elastic one. The result depends on roundoff. Perturbing the loads by one ULP, or switching between RCM and Plain numbering, changes the OpenSees path.
- **Strut:** guards an exact zero increment and stays on the current surface.
- **Tests:** disabled, `strut_parity_geo_pdmy02_plastic_hold_bifurcation`, `strut_parity_geo_pdmy02_single_brick`, and `strut_parity_geo_pdmy02_single_sspquad`. Removing the zero-increment hold steps passes strict parity.

## ArcLength1 adds a scalar to a vector before a dot product

- **Source:** `analysis/integrator/ArcLength1.cpp:168`, `(*deltaUstep)^(*deltaUhat) + alpha2*deltaLambdaStep`. In C++, `^` binds looser than `+`, so this evaluates as `deltaUstep ^ (deltaUhat + alpha2*deltaLambdaStep)`. The scalar is added to every entry of `deltaUhat`.
- **Effect:** the corrector's denominator differs from the published method whenever `alpha != 0`.
- **Strut:** reproduced.
- **Tests:** `strut_parity_analysis_arc_length1_line_search_probe` and the other `ArcLength1` cases pass.

## Commands the pinned binary rejects or crashes on

Strut does not implement these. The converter reports them as unsupported.

- **`TripleFrictionPendulumX`:** crashes the pinned 3.8.0 binary.
- **`elastomericBearingUFRP` (2D):** the factory rejects its documented argument list at `-P`.
- **`MinUnbalDispNorm dlambda1 -det`:** without the full positional adaptive arguments, this can segfault. The converter requires the full form before `-det`.
- **`ArcLength`/`ArcLength1`:** the Tcl parser accepts only `s alpha` and rejects the determinant and adaptive options.
- **`DistributedDisplacementControl`, `ParallelDisplacementControl`, `LoadPath`:** rejected by the single-process executable.
- **`TensionOnly`:** registered only for Python. The Tcl interpreter rejects it, so Strut tests it against hand-derived strain histories.

## Adding an entry

When parity work turns up OpenSees behavior that looks wrong, match it in Strut anyway unless it crashes or cannot be matched. Then add an entry here with the source location, the effect, what Strut does, and the affected cases. Keep the full measurements in the case's `disabled_reason` and refer to the case from here.

## SteelMP retains the previous trial response at the committed strain

- **Source:** `material/uniaxial/SteelMP.cpp:132–157` and `:159–188`.
- **Effect:** When the strain increment is at most machine epsilon, the trial call restores committed history but leaves stress and tangent from the previous trial. The Tcl factory at lines 68–78 also ignores one or two trailing optional arguments before switching to a five-number read.
- **Strut:** reproduces both behaviors.
- **Tests:** `strut_parity_material_steel_mp` covers the cyclic constitutive path.

## RambergOsgoodSteel indexes past its Newton scratch array

- **Source:** `material/uniaxial/RambergOsgoodSteel.cpp:252–276`.
- **Effect:** The iteration that reaches the limit writes and reads `trialSig[1000]` in a 1000-entry array before checking the limit.
- **Strut:** computes the same 999 scalar Newton updates without array indexing.
- **Tests:** `tests/mojo/ramberg_osgood_steel_path.mojo` exercises convergent cyclic loading. The pinned Tcl factory rejects the command before parsing parameters at lines 51–61, so the test uses hand-derived stresses and tangents.

## ModIMKPinching treats zero capping capacity as exhausted

- **Source:** `material/uniaxial/ModIMKPinching.cpp:660–665`.
- **Effect:** At a deterioration event it sets capping damage to one when the capping energy capacity is zero and the previous capacity checks did not trigger.
- **Strut:** reproduces the capacity check in the original order.
- **Tests:** `strut_parity_material_mod_imk_pinching` covers nonzero capacities and cyclic deterioration.

## ModIMKPinching initializes legacy capping history inconsistently

- **Source:** `material/uniaxial/ModIMKPinching.cpp:144–158` and `:1102–1108`.
- **Effect:** The short constructor runs the reset before assigning the default spring factor. The reset also swaps the initial committed positive and negative capping displacements. The first non-repeated trial reinitializes the stiffness and both capping points.
- **Strut:** uses a deterministic zero spring factor for the short form and initializes the capping points on the first trial.
- **Tests:** `strut_parity_material_mod_imk_pinching` supplies the spring factor and exercises the first-trial initialization and subsequent reversals.

## SteelBRB keeps the last trial on revert

- **Source:** `material/uniaxial/SteelBRB.cpp:136–152` and `:313–317`.
- **Effect:** A zero strain increment reports the committed stress with the elastic tangent. Reverting leaves the trial strain, stress, and tangent intact. The next trial still starts from the committed internal variables.
- **Strut:** reproduces both behaviors.
- **Tests:** `strut_parity_material_steel_brb` covers cyclic loading and elastic unloading.

## Steel02Fatigue reverts rainflow counters to their initial values

- **Source:** `material/uniaxial/Steel02Fatigue.cpp:492–512` and `:1045–1096`.
- **Effect:** Commit saves the steel response, strength reduction, and failure flag. It leaves the committed rainflow counters at their initial values, so a revert discards counted cycles while retaining the last committed yield-strength reduction.
- **Strut:** reproduces the counter reset and retained reduction.
- **Tests:** `strut_parity_material_steel02_fatigue` covers cyclic strength deterioration.

## ConfinedConcrete01 can keep the committed response at the envelope endpoint

- **Source:** `material/uniaxial/ConfinedConcrete01.cpp:1028–1041`.
- **Effect:** The interpolation search uses a strict strain comparison. A trial at the final envelope sample, or in the interval between the last sample and the cutoff strain, can retain the stress and tangent restored at the start of the trial.
- **Strut:** reproduces the strict interpolation comparison and the cutoff.
- **Tests:** `strut_parity_material_confined_concrete01` exercises the generated envelope and cyclic unloading.

## Concrete07 can keep trial history from a prior trial

- **Source:** `material/uniaxial/Concrete07.cpp:113–137`, `:141–166`, and `:443–446`.
- **Effect:** The strain-only setter leaves the crack-closure trial history intact between trials. The combined setter restores the committed zero-crossing strain. The negligible-increment branch restores stress but leaves the preceding trial tangent.
- **Strut:** uses the combined setter behavior in fiber sections and the strain-only behavior in trusses. Both preserve the tangent on negligible increments.
- **Tests:** `strut_parity_material_concrete07` covers cyclic loading and crack closure.

## Concrete07 can report zero strain on a cracked unloading branch

- **Source:** `material/uniaxial/Concrete07.cpp:785–791` and `:914–920`.
- **Effect:** The branch overwrites the trial strain with zero, clears stress, and retains the preceding trial tangent. The overwritten strain is committed.
- **Strut:** reproduces the trial strain overwrite and tangent retention.
- **Tests:** `strut_parity_material_concrete07` covers cyclic unloading after cracking.

## Concrete07 reads an unset tensile stress after spalling

- **Source:** `material/uniaxial/Concrete07.cpp:391–427`.
- **Effect:** The spalled branch marks the material cracked without assigning the local tensile stress used immediately afterward to compute tensile secant stiffness.
- **Strut:** supplies the trial history's tensile maximum stress as the deterministic value on this branch.
- **Tests:** `strut_parity_material_concrete07` verifies cracking and reversal over the fixture's strain range.

## BarSlip overwrites the selected strength damage limit

- **Source:** `material/uniaxial/BarSlipMaterial.cpp:193–211`, `:466`, and `:1655–1666`.
- **Effect:** Envelope initialization replaces the constructor's strength damage limit with a bond-dependent value even in the no-damage mode. When energy capacity is reached, the update can apply that replacement limit.
- **Strut:** reproduces the limit overwrite for all modes.
- **Tests:** `strut_parity_material_bar_slip` covers the cyclic envelope and linear strength damage.

## ViscoelasticGap can pull while the gap is still closed

- **Source:** `material/uniaxial/ViscoelasticGap.cpp:131–160` and `ViscoelasticGap.h:55–65`.
- **Effect:** The spring and velocity term are summed without a force sign check. A high positive opening rate can produce positive force before the gap opens. The material also inherits a zero damping tangent despite its rate-dependent force.
- **Strut:** reproduces the force sum, the closed-gap stiffness, and the zero damping tangent.
- **Tests:** `strut_parity_material_viscoelastic_gap` exercises repeated impact and separation.

## Hertzdamp uses a negative contact tangent and retains the impact coefficient on revert

- **Source:** `material/uniaxial/Hertzdamp.cpp:138–168` and `:218–227`.
- **Effect:** The reported contact tangent has the opposite sign from the derivative with respect to strain. The impact coefficient is mutable trial state and is omitted from the revert operation.
- **Strut:** reproduces the tangent sign and preserves the impact coefficient on revert.
- **Tests:** `strut_parity_material_hertzdamp` exercises contact and rebound.

## CoulombDamper tests the damping coefficient instead of the flip method

- **Source:** `material/uniaxial/CoulombDamperMaterial.cpp:352–407`.
- **Effect:** After too many sign flips, the damping-tangent mode returns a rate-proportional force only when the configured damping coefficient equals three. The tangent still returns that coefficient for other values.
- **Strut:** reproduces the force check and tangent.
- **Tests:** `strut_parity_material_coulomb_damper` covers cyclic sliding and the low-rate transition.

## Maxwell can report an undefined damping tangent at zero strain

- **Source:** `material/uniaxial/Maxwell.cpp:181–189`.
- **Effect:** With `-returnD`, the damping tangent divides current stress by strain without a zero-strain check.
- **Strut:** reproduces the quotient.
- **Tests:** `strut_parity_material_maxwell` covers the regular stress relaxation and reversal path.
