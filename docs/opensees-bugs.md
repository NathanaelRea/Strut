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

## Rigid diaphragm runtime checks the retained node twice

- **Source** `runtime/commands/domain/rigid_links.cpp:301–307`.
- **Effect** The loop checks the retained node's dimensions and DOF count where it says it checks the constrained node. A constrained node with shorter coordinates can reach the three-coordinate read.
- **Strut** Both batch front ends use zero for an absent coordinate when constructing the typed diaphragm matrix, following the Python converter.
- **Cases** The mixed-model topology unit test uses three-coordinate, six-DOF diaphragm nodes. No enabled off-dimension diaphragm parity case was identified.

## Rigid link lookup can dereference a missing constrained node

- **Source** `runtime/commands/domain/rigid_links.cpp:55–64` and `:166–175`.
- **Effect** The check after the constrained-node lookup tests the retained pointer again, so a missing constrained node can reach the coordinate read.
- **Strut** The native command reports the missing node as a script error. The Python converter does not register `rigidLink`.
- **Cases** No enabled direct-Tcl case invokes `rigidLink`.

## HystereticSM's negative XY alias uses the global coordinate order

- **Source** `material/uniaxial/HystereticSMMaterial.cpp:144–172` and `:272–275`.
- **Effect** `-negEnvXY` appends negative envelope pairs without setting the global XY ordering flag. Used alone, it reads force first and deformation second, the same order as `-negEnv`.
- **Strut** Both Tcl front ends preserve the global ordering behavior. An explicit XY order flag or a positive XY envelope flag switches both envelopes to deformation first.
- **Cases** The native uniaxial typed-input test exercises `-negEnvXY` with and without global XY ordering. No enabled recorder parity case using the alias was identified.

## Planar singleFPBearing skips the shear distance option

- **Source** `element/frictionBearing/SingleFPSimple2d.cpp:123,131–155`.
- **Effect** The factory compares the option pointer to the `"-shearDist"` literal by address. The parsed option does not match and the bearing keeps its default shear distance of zero.
- **Strut** Both Tcl front ends reject the planar option. Omitting it preserves the OpenSees default.
- **Cases** `strut_parity_elem_single_fp_2d` uses the default. `test_planar_single_fp_bearing_reports_unsupported_shear_distance` checks rejection.

## The legacy spatial forceBeamColumnCBDI selects the regular force element

- **Source** `element/forceBeamColumn/TclForceBeamColumnCommand.cpp:497–528,1507–1526`.
- **Effect** Both legacy Tcl parsing paths select CBDI in two dimensions and use the regular force beam-column for the same spelling in three dimensions.
- **Strut** Both Tcl front ends apply CBDI settings in two dimensions and lower the spatial spelling to `forceBeamColumn3d`.
- **Cases** `strut_parity_elem_force_beam_cbdi` exercises the planar branch. The native element dump test compares both dimensions.

## FullGenEigenSolver returns the smallest modes with `-findLargest`

- **Source** `system_of_eqn/eigenSOE/FullGenEigenSolver.cpp:83,252–258,370–390`.
- **Effect** The solver accepts `findSmallest` but always sorts eigenvalues in ascending order and selects from the beginning of that order.
- **Strut** The batch Tcl front ends ignore `-findLargest` when a FullGenLapack alias selects this solver.
- **Cases** The native batch eigen test exercises the flag combination. `strut_parity_analysis_modal_damping_single_ratio` uses FullGenLapack with its default ordering.

## Legacy modalDamping can index past the available modes

- **Source** `tcl/commands.cpp:8748–8759,8774–8783`.
- **Effect** The command warns that it ignores excess factors but its assignment loop uses the argument count to index a vector sized to the mode count.
- **Strut** Both batch Tcl front ends truncate excess factors to the available mode count.
- **Cases** The native batch eigen test covers excess factors. No enabled recorder parity case using excess factors was identified.

## SecantNewton ignores the bare `-initial` flag

- **Source** `tcl/commands.cpp:3998–4039`.
- **Effect** The option loop accepts `-initial` by skipping it. Both tangents keep their current settings unless changed through `-iterate` or `-increment`.
- **Strut** Both batch Tcl front ends preserve the tangent settings when they encounter the bare flag.
- **Cases** `strut_parity_analysis_secant_newton_static` and `strut_parity_analysis_secant_newton_transient` exercise the bare flag.

## A BeamContact2D friction update applies to all ContactMaterial2D instances

- **Source** `material/nD/UWmaterials/ContactMaterial2D.cpp:48,408–425,497`.
- **Effect** Updating the friction flag on a selected element changes a static material flag. Other instances observe the same switch.
- **Strut** Both batch Tcl front ends stage one domain-wide flag when the element selection intersects BeamContact2D.
- **Cases** `strut_parity_geo_beam_contact2d_slide` and `strut_parity_geo_beam_contact2d_slide_displacement` exercise the staged update.

## LoadControl ignores an incomplete adaptive argument list

- **Source** `analysis/integrator/LoadControl.cpp:58–87`.
- **Effect** The factory reads the iteration count and increment bounds only when all three arguments follow the initial increment. One or two trailing arguments leave the defaults in effect.
- **Strut** Both batch Tcl front ends preserve the fixed increment for an incomplete list of positional adaptive arguments.
- **Cases** `opensees_source_example_8_1` and the focused native batch analysis test exercise the partial form.
