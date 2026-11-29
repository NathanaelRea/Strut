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

## PM4Sand's elastic-strain accessor returns total strain

- **Source:** `material/nD/UWmaterials/PM4Sand.cpp:1041–1045`. The comment describes returning `-mEpsilonE`, but the function assigns `mEpsilon` to the return buffer and negates it.
- **Effect:** Direct callers receive total strain even after plastic strain accumulates.
- **Strut:** PM4Sand's elastic-strain accessor is pending.
- **Tests:** No parity recorder exercises this accessor. `strut_parity_geo_pm4sand_single_quad` records the ordinary `strain` response.

## PM4Sand shares the material stage across tags

- **Source:** `material/nD/UWmaterials/PM4Sand.cpp:56` and `:769–778`.
- **Effect:** An update to either `updateMaterialStage` or `materialState` writes the class-wide `me2p` variable after a matching tag accepts the parameter. Other PM4Sand tags then use the same stage. `wipe` destroys material objects but leaves the static flag in that OpenSees process.
- **Strut:** reproduces stage sharing across PM4Sand tags in an analysis domain.
- **Tests:** `strut_parity_geo_pm4sand_single_quad` switches a single tag. It does not cover cross-tag or post-`wipe` effects.


## PM4Sand keeps reversal pressure changes from rejected trials

- **Source:** `material/nD/UWmaterials/PM4Sand.cpp:449–452`, `:1050–1059`, and `:1069–1083`.
- **Effect:** A trial reversal updates the fabric-pressure product, pressure, and first-reversal flag in place. The next iteration restores the backstress and fabric tensors from committed storage while the reversal-pressure scalars retain the rejected trial's updates. Different trial sequences can therefore produce different converged paths.
- **Strut:** reproduces the in-place scalar updates and the committed tensor restore.
- **Tests:** the `strut_parity_geo_pm4sand_single_*` cases exercise cyclic reversals. The quad uses a shear increment of 0.000475. At 0.0005 a near-zero shear-stress sample exceeded the default comparison threshold by a factor of 1.31, even though replaying the exact OpenSees trial strains through the material agreed to about 1.1e-9 across the history.

## PM4Sand's Modified Euler method retains fabric increments when the dilation check fails

- **Source:** `material/nD/UWmaterials/PM4Sand.cpp:1439–1442`, `:1512–1520`, `:1588–1597`, and `:1647–1669`.
- **Effect:** A nonnegative plastic multiplier leaves the predictor or corrector's fabric increment at its previous substep value if the corresponding dilation test fails. At the minimum substep, accepting a step above the error tolerance updates stress and backstress while leaving fabric alone.
- **Strut:** reproduces both branches.
- **Tests:** the `strut_parity_geo_pm4sand_single_*` cases cover the Modified Euler method as part of the default integration scheme.

## ManzariDafalias substep wrappers pass uninitialized elastic moduli

- **Source:** `material/nD/UWmaterials/ManzariDafalias.cpp:1028–1118` and `:1129–1200`. The strain-limited wrapper also falls through to Forward Euler for schemes 7 and 8.
- **Effect:** Strain-limited schemes 7–9 and energy-limited schemes 0 and 4 can enter substeps with uninitialized local shear and bulk moduli. In the pinned plane-strain quad, all five nominal schemes stopped during the plastic confinement stage with a NaN convergence norm. Scheme 6 reinitializes these moduli inside Runge–Kutta and completed the cycle.
- **Strut:** executes the defined branches and rejects a subdivision that would use uninitialized moduli.
- **Tests:** observed using the loading sequence of `strut_parity_geo_manzari_single_quad` with the indicated optional constructor argument.

## ManzariDafalias Forward Euler shadows its stress-ratio tensor

- **Source:** `material/nD/UWmaterials/ManzariDafalias.cpp:1230–1242`.
- **Effect:** The conditional declaration writes a new local vector. The stress-ratio tensor used in the plastic multiplier and tangent remains zero.
- **Strut:** reproduces the zero stress-ratio vector for Forward Euler.
- **Tests:** a strain replay of `strut_parity_geo_manzari_single_quad` configured with scheme 5 agreed with the OpenSees stress path within 5.2e-10.

## ManzariDafalias Tcl stressCorrection reads an unset integer slot

- **Source:** `material/nD/UWmaterials/ManzariDafalias.cpp:767–770`, `domain/component/ElementStateParameter.cpp:83–120`, and `domain/component/Parameter.cpp:192–200`.
- **Effect:** Tcl sends the requested value in `Information.theDouble`, but the model uses `theInt`. Inspection of the pinned executable showed zero in the integer slot for both requested values 0 and 1, so both disabled correction.
- **Strut:** reproduces the pinned Tcl and staged JSON behavior by disabling correction when this parameter is supplied.
- **Tests:** measured with the cyclic quad setup. Enabled fixtures use the default correction flag.

## ManzariDafalias Runge–Kutta 45 skips two backstress increments

- **Source:** `material/nD/UWmaterials/ManzariDafalias.cpp:1746–1750`, `:1831–1843`, and `:1851–1863`.
- **Effect:** The third and fourth stage backstress increments are initialized to zero and never assigned. Both increments are subsequently used in the predictors and the error estimate.
- **Strut:** preserves those zero increments.
- **Tests:** the scheme 45 variant of the quad loading sequence failed convergence in OpenSees on the first shear loading leg, after 10 steps.

## ManzariDafalias shares the stage, but initializes only the selected copies

- **Source:** `material/nD/UWmaterials/ManzariDafalias.cpp:58`, `:732–746`, `:4750–4772`, and `domain/component/MaterialStageParameter.cpp:58–80`.
- **Effect:** The static stage applies to all tags, while `Elastic2Plastic()` runs only on the copies reached by the stage parameter. The domain-wide command stops at the first matching element. Other copies can keep a different initial stress projection or critical stress ratio.
- **Strut:** applies the shared stage in the domain and initializes the selected element copies.
- **Tests:** the `strut_parity_geo_manzari_single_*` cases each switch one element from elastic confinement to elastoplastic shear.

## PressureDependMultiYield03 inherits the zero-strain reversal test

- **Source:** `material/nD/soil/PressureDependMultiYield03.cpp:2180–2194`.
- **Effect:** Reconstructing and subtracting two equal stresses at a zero strain increment can produce a signed residual at floating-point precision. The residual can trigger load reversal even without a change in strain.
- **Strut:** evaluates the source reversal test for the 03 variant.
- **Tests:** the enabled cyclic 03 fixture exercises reversals under load. It does not use zero-strain holds as an independent parity assertion.

## PressureDependMultiYield03 writes past the end of its send buffer

- **Source:** `material/nD/soil/PressureDependMultiYield03.cpp:1167–1242`.
- **Effect:** The final serialized shear stress uses index `79 + numOfSurfaces * 8`, equal to the buffer length.
- **Strut:** stores the stress snapshot in each integration point's typed state.
- **Tests:** the serial 03 parity cases do not exercise OpenSees channel serialization.

## PM4Silt shares its stage and retains scalars across trial evaluations

- **Source:** `material/nD/UWmaterials/PM4Silt.cpp:57`, `:767–818`, `:1071–1129`, and `:1464–1710`.
- **Effect:** Stage updates affect all PM4Silt instances after a matching tag accepts the change. A rejected trial can change the measured reversal pressure and the bounding ratio used to calculate the next trial's moduli. Replaying committed strains alone can produce a different effective-stress path.
- **Strut:** Shares the stage across PM4Silt points within a domain. It restores committed reversal and fabric tensors and retains the pressure scalars and current bounding ratio across trial evaluations.
- **Tests:** The cyclic PM4Silt cases use these state transitions. Replaying all recorded OpenSees trial strains for the confined quad reproduced its committed stresses within 1.1e-11.

## PM4Silt returns total strain from its elastic-strain accessor

- **Source:** `material/nD/UWmaterials/PM4Silt.cpp:1062–1066`.
- **Effect:** The accessor reads the total strain vector after plastic strain has accumulated.
- **Strut:** The `strain` recorder returns total strain. The elastic-strain accessor has no dedicated recorder.
- **Tests:** The cyclic PM4Silt cases record the ordinary `strain` response.

## SAniSandMS has placeholder integration schemes

- **Source:** `material/nD/UANDESmaterials/SAniSandMS.cpp:1112–1159`, `:1216–1259`, and `:1459–1470`.
- **Effect:** Requested Backward Euler emits a diagnostic and skips integration. Modified Euler leaves the elastically predicted stress and does not update plastic variables. Forward Euler uses Runge–Kutta, and the advertised subdivision methods terminate the reference process.
- **Strut:** Preserves the defined placeholder and fallback responses. It reports an error if a subdivision scheme is used in the plastic stage.
- **Tests:** The enabled SAniSandMS cyclic cases exercise the default Runge–Kutta scheme.

## SAniSandMS reads fewer tolerance arguments than its factory advertises

- **Source:** `material/nD/UANDESmaterials/SAniSandMS.cpp:99–155`.
- **Effect:** With four optional values the specified yield tolerance is skipped. With five optional values it reads the yield tolerance and leaves the residual tolerance unchanged.
- **Strut:** Matches those argument counts in Tcl and JSON.
- **Tests:** The cyclic cases use the default tolerances.

## SAniSandMS composes the consistent tangent at the old substep position

- **Source:** `material/nD/UANDESmaterials/SAniSandMS.cpp:1580–1581`, `:1913–1929`, and `:2417–2424`.
- **Effect:** A successful single substep produces a zero consistent tangent because both the previous tangent and the old position are zero. The stress-direction term in the stage tangent also converts the flow direction twice, affecting its shear terms.
- **Strut:** Matches the substep composition order and the two shear conversions.
- **Tests:** The default-tangent cyclic SAniSandMS cases exercise consistent tangent assembly. Some reference configurations reach the nonlinear iteration limit, so the enabled cases use paths that complete with strict parity.

## SAniSandMS state output is sensitive to roundoff on the yield axis

- **Source:** `material/nD/UANDESmaterials/SAniSandMS.cpp:1057–1072` and `:2432–2451`.
- **Effect:** The `state` response normalizes the stress difference by a floor of 1e-10 before projecting the reversal direction. Early in the prescribed elastic confinement path, this can magnify tiny differences around the axis into differences of order 1e-4 in state column 24.
- **Strut:** Preserves the same normalization and output layout, including the committed memory radii and reversal projection.
- **Tests:** The enabled `strut_parity_geo_sanisand_ms_single_quad` and `strut_parity_geo_sanisand_ms_single_brick` cases compare displacement, stress, and strain through plastic cycles. The state recorder was used in the reference to check that the memory surface expands during those cycles.

## stressDensity freezes the strain increment after the third trial

- **Source:** `material/nD/stressDensityModel/stressDensity.cpp:611–673`.
- **Effect:** The wrapper snapshots stress, strain increment, and selected history on each of the first three trials. It reuses the third snapshot for later iterations. An increment below 1e-10 on that third trial returns an elastic response without advancing the iteration counter. Constitutive history therefore depends on the element's nonlinear trial sequence.
- **Strut:** Preserves the trial counter, the snapshots, the small-increment branch, and the live reversal-strain history.
- **Tests:** The stressDensity cyclic cases exercise trial histories and stage transitions.

## stressDensity material-stage updates ignore the requested material tag

- **Source:** `material/nD/stressDensityModel/stressDensity.cpp:451–480` and `domain/component/MaterialStageParameter.cpp:60–81`.
- **Effect:** A stressDensity point accepts a stage update without checking the material tag. Domain search ends at the first element that accepts the update. The stage is stored on the accepted points of that element.
- **Strut:** Resolves the first accepting element in Tcl conversion and updates its selected points. Element-targeted parameter commands also work without the tag.
- **Tests:** The enabled stressDensity cases activate the nonlinear stage and update Poisson's ratio.

## SDM-UC uses a fixed pressure reference in the nonlinear integration

- **Source:** `material/nD/stressDensityModel/SDM-UC.f:87–91` and `:1301–1338`, and `material/nD/stressDensityModel/stressDensity.cpp:691–725`.
- **Effect:** The supplied atmospheric pressure controls the wrapper tangent. SDM-UC uses 98.1 for its nonlinear elastic terms regardless of that parameter. With the low critical-ratio branch, each internal substep also uses the total shear increment in the stress update.
- **Strut:** Retains both behaviors.
- **Tests:** The cyclic cases use the nonlinear reference pressure, with the same atmospheric pressure as in the published example.

## stressDensity serialization overwrites nested-surface history

- **Source:** `material/nD/stressDensityModel/stressDensity.cpp:318–329`.
- **Effect:** The history loops repeatedly write the same vector slots while exporting different reversal points and centers.
- **Strut:** Maintains the full local history per integration point.
- **Tests:** Local continuum parity does not exercise OpenSees channel serialization.

## stressDensity nested-surface comparisons are sensitive to roundoff

- **Source:** `material/nD/stressDensityModel/SDM-UC.f:846–893` and `:995–1039`.
- **Effect:** The reference switches between retaining, pushing, and popping loading surfaces by comparing nearly equal stress-plane radii with no tolerance. On some paths, roundoff changes the nested surface and later committed stresses.
- **Strut:** Preserves the comparisons and the push and pop sequence. The enabled fixtures choose strain amplitudes where each solver follows the same sequence.
- **Tests:** `strut_parity_geo_stress_density_single_*` uses amplitudes of 0.00007 in quad and quadUP, 0.00012 in SSPquad, and 0.00008 in 9_4_QuadUP. The strict harness thresholds are the defaults.

## PressureDependMultiYield03 keeps a pointer to the factory's temporary reduction curve

- **Source:** `material/nD/soil/PressureDependMultiYield03.cpp:129–183`, `:462–463`, and `:1090–1106`.
- **Effect:** The Tcl factory deletes the tabulated curve after construction. Later strength-parameter updates pass the saved pointer back to surface initialization.
- **Strut:** Owns a copy of the curve and rebuilds surfaces from that copy. It derives the friction angle and limits the phase angle using the curve at initialization.
- **Tests:** `strut_parity_geo_pdmy03_single_curve` exercises tabulated surfaces. The strength updates in `strut_parity_geo_pdmy03_single_quad` use the analytical surfaces.
