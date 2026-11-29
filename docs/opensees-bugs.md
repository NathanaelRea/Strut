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

## MultiYieldSurfaceClay forces one increment

- **Source** `material/nD/soil/MultiYieldSurfaceClay.cpp:1520–1563` and `:1716–1752`.
- **Effect** The material calculates a subdivision count, then overwrites it with one. The zero-increment guard is commented out. The tangent includes the stress correction but omits differentiation of the final projection and surface translation.
- **Strut** Uses a single increment and the same tangent terms. Zero strain increments still enter the clay return mapping.
- **Tests** `strut_parity_geo_multi_yield_surface_clay_quad` applies confinement, updates the shear modulus, and reverses the shear loading twice.

## BoundingCamClay reads the reference pressure before assigning it

- **Source** `material/nD/UWmaterials/BoundingCamClay.cpp:169–245`, `:363–408`, and `:697–722`.
- **Effect** The constructors and `initialize()` leave `mp_o` uninitialized. The elastic operator reads it before the first nonzero mean stress establishes its value. The three-dimensional and plane-strain initial tangent methods also return the last trial tangent.
- **Strut** Initializes the reference pressure to zero and sets it from the elastic confinement step. The trial tangent follows the OpenSees stress update.
- **Tests** `strut_parity_geo_bounding_cam_clay_quad` uses a zero pressure coefficient and an explicit elastic confinement stage.

## J2CyclicBoundingSurface uses integer division in the tangent

- **Source** `material/nD/UWmaterials/J2CyclicBoundingSurface.cpp:510–535` and `:726–754`.
- **Effect** The expression `1 / 3` is zero, so the fourth-order deviatoric operator used in the tangent is the identity matrix. The elastic predictor and viscosity also use the resulting matrix.
- **Strut** Uses the same stiffness, including the unprojected normal terms.
- **Tests** `strut_parity_geo_j2_cyclic_bounding_surface_quad` exercises the elastic predictor and subsequent cyclic plastic response.

## J2CyclicBoundingSurface can return stale stress on a small deviatoric increment

- **Source** `material/nD/UWmaterials/J2CyclicBoundingSurface.cpp:295–303`, `:362–368`, and `:417–426`.
- **Effect** The early return updates the effective stress with the volumetric increment but skips the total stress assignment. The element reads the total stress, which is still the most recent trial value.
- **Strut** Retains the total stress through the same early-return path.
- **Tests** `strut_parity_geo_j2_cyclic_bounding_surface_quad` enters the material with zero strain increments during the stage switch.

## J2CyclicBoundingSurface accepts an unused initial hardening parameter

- **Source** `material/nD/UWmaterials/J2CyclicBoundingSurface.cpp:116–128`, `:164–176`, and `:538–542`.
- **Effect** The factory accepts and stores the argument labeled `k_in`. The hardening function uses only `h` and `m`.
- **Strut** Accepts the argument as `h0` for Tcl and JSON interchange and follows the reference hardening function.
- **Tests** `strut_parity_geo_j2_cyclic_bounding_surface_quad`.

## PressureDependentElastic3D recorders can recompute the last stress

- **Source** `material/nD/PressureDependentElastic3D.cpp:151–226` and `:235–241`.
- **Effect** The modulus scales with the signed committed mean stress, clamped from below at the cutoff. Compression therefore uses the cutoff for the usual positive cutoff value. The stress recorder recomputes stress with the newly committed pressure and can differ from the stress used during equilibrium.
- **Strut** Scales the modulus with the same signed pressure and recomputes recorded stresses after commit.
- **Tests** `strut_parity_geo_pressure_dependent_elastic_brick` ramps the signed pressure above the cutoff before cyclic shear.

## SSPbrickUP caches solid mass when material density changes

- **Source** `element/UWelements/SSPbrickUP.cpp:334`, `:765–780`, and `:2282–2303`.
- **Effect** The element uses the new material density for body forces but retains the mass assembled when it joined the domain.
- **Strut** Changes body forces and retains the cached solid mass for `PressureDependentElastic3D` density updates.
- **Tests** The pressure-dependent elastic material supports the update. The current strict parity fixture updates Young's modulus.

## CycLiqCP reads past the plane-strain input vector

- **Source** `material/nD/CycLiqCPPlaneStrain.cpp:100–109`.
- **Effect** `setTrialStrain` reads slot 3 for shear in a three-component input. In the pinned release binary, the out-of-range read contributed no measurable shear in a confined quad probe.
- **Strut** Uses zero plane-strain shear in the constitutive update. The three-dimensional update uses all six components.
- **Tests** `strut_parity_geo_cyc_liq_cp_brick` verifies the three-dimensional shear path. The confined quad probe produced negligible shear and failed to converge in OpenSees.

## CycLiqCP requires a nonzero stress ratio when entering plastic response

- **Source** `material/nD/CycLiqCP.cpp:620–623` and `matrix/Matrix.cpp` in scalar division.
- **Effect** Direct entry into stage 1 at an isotropic zero deviatoric stress divides by zero while forming the loading normal.
- **Strut** Reports the zero stress ratio at the same operation.
- **Tests** `strut_parity_geo_cyc_liq_cp_brick` seeds its stress ratio with an elastic shear step before switching stages.

## CycLiqCP doubles the plastic tangent contraction twice

- **Source** `material/nD/CycLiqCP.cpp:832–840`.
- **Effect** The plastic correction denominator adds eight times the same stress-flow contraction.
- **Strut** Reproduces the factor of eight.
- **Tests** `strut_parity_geo_cyc_liq_cp_brick` enters the plastic shear correction.

## CycLiqCP mixes matrix sizes when forming the plastic tangent

- **Source** `material/nD/CycLiqCP.cpp:120,235,807,830` and `matrix/Matrix.cpp:651–675`.
- **Effect** The release build adds entries from a 6×6 identity to a 3×3 tensor in column-major order. Its first nine entries contribute to xx and one yz component, altering the volumetric and shear terms of the tangent.
- **Strut** Uses the equivalent symmetric contributions to xx and yz when forming the elastic contractions.
- **Tests** `strut_parity_geo_cyc_liq_cp_axial_load` couples axial force equilibrium with two shear reversals and records stress, strain, and displacement at every step.

## CycLiqCPSP uses different normalizations for Lode angles

- **Source** `material/nD/CycLiqCPSP.cpp:560–576,644–653,938–956,990–1003`.
- **Effect** The angle used to update the peak stress ratio divides the stress ratio tensor by its squared norm. Bounding-surface projection and capping use the norm. An exactly isotropic starting stress terminates in the release matrix division before the special-case loading normal is reached.
- **Strut** Uses both normalizations at the corresponding locations and reports an exactly zero ratio at the same division.
- **Tests** `strut_parity_geo_cyc_liq_cpsp_brick` and `strut_parity_geo_cyc_liq_cpsp_quadup` seed nonzero stress ratios in an elastic stage before plastic cycling.

## CycLiqCPSP mixes matrix sizes when forming the plastic tangent

- **Source** `material/nD/CycLiqCPSP.cpp:119,358,1149,1196` and `matrix/Matrix.cpp:651–675`.
- **Effect** The plastic tangent reads the first nine column-major entries of a 6×6 identity as a 3×3 tensor, shifting the volumetric correction into xx and one yz component.
- **Strut** Uses the same equivalent symmetric contraction as for CycLiqCP with the separate CycLiqCPSP hardening and dilation terms.
- **Tests** `strut_parity_geo_cyc_liq_cpsp_quadup` couples axial force equilibrium with the plastic tangent.

## The cyclic liquefaction materials read integer stages from a double-valued parameter

- **Source** `domain/component/ElementStateParameter.cpp:83–135`, `domain/component/Parameter.cpp:192–203`, and `material/nD/CycLiqCPSP.cpp:1536–1543`.
- **Effect** Tcl `setParameter` supplies a double even though the material reads the integer slot. In the pinned release, passing `1` with `setParameter` selects elastic stage 0. The dedicated `updateMaterialStage` command passes an integer.
- **Strut** Selects stage 0 for the double-valued parameter path when an element registers the cyclic material.
- **Tests** `strut_parity_geo_cyc_liq_cpsp_brick` exercises the double-valued update between stages 2 and 1.

## Transformation constraints update affected elements twice

- **Source** `analysis/handler/TransformationConstraintHandler.cpp:258–300,451–481`, `analysis/model/AnalysisModel.cpp:556–587`, and `domain/domain/Domain.cpp:2250–2272`.
- **Effect** The handler updates elements touching constrained nodes when it applies loads. The domain then updates those elements again at the same displacement. In CycLiqCPSP the first trial can change the peak stress ratio used by the second trial.
- **Strut** Runs both CycLiqCPSP trials for transformed elements and reuses the resulting stress and tangent during assembly. Initial load-control application and displacement-control reference formation use only the handler's update.
- **Tests** `strut_parity_geo_cyc_liq_cpsp_quadup` exercises the two updates under coupled axial force and shear displacement control.

## FluidSolidPorous shares its atmospheric pressure across wrapper tags

- **Source** `material/nD/soil/FluidSolidPorousMaterial.cpp:28`, `:116`, and `:284–288`.
- **Effect** The last wrapper declaration sets the atmospheric pressure used by every wrapper's excess pressure cap. The tangent still includes the full combined bulk modulus at the cap.
- **Strut** Uses the last declared atmospheric pressure and retains the reference tangent.
- **Tests** `strut_parity_geo_fluid_solid_porous_sspbrickup` verifies the combined bulk modulus and pressure response below the cap.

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
