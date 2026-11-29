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

## ASDShellT3 keeps the tangent captured by Rayleigh damping

- **Source:** `element/shell/ASDShellT3.cpp:803–827` does not call `Element::commitState()`. The base class captures the tangent on activation in `element/Element.cpp:185–197`.
- **Effect:** `betaKcomm` keeps using the stiffness captured on activation.
- **Strut:** retains the captured ASDShellT3 contribution in the transient Rayleigh matrix.
- **Tests:** the transient segment of `strut_parity_elem_shell_asdshellt3_reduced` applies `betaKcomm`.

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

## ShellNLDKGT uses different kinematics for initial and current stiffness

- **Source:** `element/shell/ShellNLDKGT.cpp:941–963` and `:1535–1555` use opposite orientations for the initial and current frame transformations. The current path clears the quadratic strain increment at `:1657`, while the initial path retains it at `:1054–1059`.
- **Effect:** initial stiffness can use a different frame and section trial strain from the current stiffness. The current tangent still includes the initial-stress term at `:1770–1783`.
- **Strut:** reproduces the separate transformations and strain increments.
- **Tests:** `strut_parity_elem_shell_nldkgt_nonlinear` covers the current tangent during cyclic and transient analysis.

## ShellNLDKGT's committed Rayleigh tangent overwrites the trial strain

- **Source:** `domain/domain/Domain.cpp:2154–2168` commits the nodes first. `element/Element.cpp:81–85` and `element/shell/ShellNLDKGT.cpp:436–455` evaluate the tangent for committed Rayleigh damping before committing the shell's trial section strain.
- **Effect:** the tangent re-evaluation sees zero displacement increment and replaces the current trial strain with the previous committed strain, changing the material history when `betaKcomm` is active.
- **Strut:** reproduces the node-first ordering in the static and transient accepted-step paths.
- **Tests:** the transient phase of `strut_parity_elem_shell_nldkgt_nonlinear` applies `betaKcomm`.

## ShellMITC9 whole-element section recorder changes vector size

- **Source:** `element/shell/ShellMITC9.cpp:481–506` allocates 72 response entries for `stresses` and `strains`. Lines 518–556 pass back an 84-entry vector with 72 entries filled.
- **Effect:** the pinned 3.8.0 binary aborts with a heap allocator error when the cyclic ShellMITC9 model records whole-element strains and stresses alongside forces.
- **Strut:** ShellMITC9 parity uses nodal displacements and reactions. Whole-element section recorder parity is unavailable.
- **Tests:** the pinned binary completes `strut_parity_elem_shell_mitc9_nonlinear` with the nodal recorders.

## TenNodeTetrahedron scales its determinant before quadrature

- **Source:** `element/tetrahedron/TenNodeTetrahedron.cpp:223–229`, `:1273–1285`, and `:2122–2133` use a determinant divided by six and Gauss weights of 1/24. The gradients at `:2134–2185` use corner-only cofactors with the quadratic determinant.
- **Effect:** an affine element integrates stiffness, mass, and body force over one sixth of the physical volume. On curved elements the gradients also retain the affine corner cofactors.
- **Strut:** reproduces the quadrature scaling and the corner cofactors.
- **Tests:** `strut_parity_elem_ten_node_tetrahedron_cyclic` exercises a curved midside, body force, and cyclic plastic response.

## TenNodeTetrahedron writes all-point responses into a six-entry vector

- **Source:** `element/tetrahedron/TenNodeTetrahedron.cpp:1844–1883` allocates six entries and writes 24 when handling `stresses` or `strains`.
- **Effect:** the whole-element response can write out of bounds.
- **Strut:** uses the integration-point recorder form.
- **Tests:** `strut_parity_elem_ten_node_tetrahedron_cyclic` records point four with `material 4 stress` and `material 4 strain`.

## SixNodeTri uses node four's coordinates on the final pressure segment

- **Source:** `element/fourNodeQuad/SixNodeTri.cpp:1428–1438` computes the segment from node six to node one using node four as the geometric endpoint. Lines 1471–1475 still assign the endpoint force to node one.
- **Effect:** nonzero boundary pressure may produce a nonzero resultant on the closed triangle. The Tcl factory also ignores incomplete optional load groups at `runtime/commands/modeling/element/plane.cpp:1231–1253`.
- **Strut:** reproduces the closing segment and the Tcl argument handling.
- **Tests:** `strut_parity_elem_tri6n_cyclic` uses nonzero pressure on a curved triangle.

## MVLEM_3D inertia-resisting force and uniform ground input

- **Source:** `element/mvlem/MVLEM_3D.cpp:2183–2231` and `2320–2368`.
- **Effect:** With nonzero density, the inertia-inclusive residual adds the transformed local force to a vector already containing the global resisting force. It therefore contains twice the material and elastic force, plus inertia. The effective tangent still uses the ordinary element stiffness. The uniform-excitation method updates temporary force vectors that the subsequent resisting-force method overwrites.
- **Strut:** The dynamic element response doubles the material and elastic force and uses the ordinary stiffness with the transformed mass matrix. Ordinary reactions have the undoubled force. The wall mass does not generate uniform-excitation loads.
- **Tests:** `strut_parity_elem_mvlem_3d_cyclic` exercises the inertia-inclusive force and the discarded uniform-excitation load on a wall with nonzero density.

## MVLEM_3D committed-stiffness Rayleigh damping

- **Source:** `element/mvlem/MVLEM_3D.cpp:748–769` and `element/Element.cpp:81–88,185–201`.
- **Effect:** The wall commits its fiber and shear materials without refreshing the base element's stored Rayleigh tangent. Once enabled, the committed-stiffness term continues to use the tangent captured on activation.
- **Strut:** The transient solver holds the wall's committed-stiffness contribution at the tangent captured when committed-stiffness damping is activated. The initial and current stiffness terms use their respective tangents.
- **Tests:** The damped transient in `strut_parity_elem_mvlem_3d_cyclic` activates Rayleigh damping after the cyclic static stages.

## MVLEM_3D local force recorder reads a shared vector

- **Source:** `element/mvlem/MVLEM_3D.cpp:63,3138–3146,3174–3176`.
- **Effect:** The local force response returns the class-wide scratch vector without recomputing the requested element's force. A preceding residual evaluation or a recorder on another wall can change that response.
- **Strut:** The supported `forceG` recorder evaluates the requested wall's global force. The local-force recorder is unsupported.
- **Tests:** `strut_parity_elem_mvlem_3d_cyclic` records `forceG`.

## SFI_MVLEM_3D uses a different mass operator in the dynamic residual

- **Source:** `element/mvlem/SFI_MVLEM_3D.cpp:2276–2303,2330–2376,2489–2547` and `matrix/Vector.cpp:329–405`.
- **Effect:** The element assembles its mass using the full `24 + m` transformation. For the residual acceleration it multiplies that matrix into a 24-entry vector, so the column-major pointer advances by 24 instead of `24 + m`. The residual also adds the ordinary element force twice when density is nonzero. The uniform excitation contribution is discarded when the resisting force overwrites the scratch vectors.
- **Strut:** The mass and Rayleigh mass terms use the full transformation. Transient assembly applies the reference's packed-matrix interpretation to the residual inertia only, doubles the material and elastic force when density is nonzero, and omits the element mass from ground-excitation loads.
- **Tests:** `strut_parity_elem_sfi_mvlem_3d_cyclic` uses positive density. Concentrated masses give the reference a convergent transient despite the mismatched residual and tangent.

## SFI_MVLEM_3D keeps the stiffness captured when Rayleigh damping is enabled

- **Source:** `element/mvlem/SFI_MVLEM_3D.cpp:854–865` and `element/Element.cpp:81–88,185–201`.
- **Effect:** Wall commit advances the FSAM states without refreshing the base element's committed-stiffness Rayleigh tangent.
- **Strut:** The wall keeps the tangent captured when the committed-stiffness coefficient is enabled. Initial and current stiffness damping use their respective tangents.
- **Tests:** `strut_parity_elem_sfi_mvlem_3d_cyclic` enables current, initial, and committed-stiffness Rayleigh damping for its transient steps.

## SFI_MVLEM_3D global recorder uses the cached force

- **Source:** `element/mvlem/SFI_MVLEM_3D.cpp:3030–3053`.
- **Effect:** The corner-force recorder reads the last evaluated force. A transient force recorded before a reaction recorder includes inertia and damping, while the same force after the reaction recorder reflects the recomputed ordinary resisting force. A material commit can also change the stresses used by the reaction calculation.
- **Strut:** The recorder uses converged panel stresses until the reaction calculation refreshes them. A transient read before that refresh uses the reference's inertia projection and Rayleigh terms.
- **Tests:** `strut_parity_elem_sfi_mvlem_3d_cyclic` records global force on both sides of the nodal reaction recorder.

## ASDShellT3 SecStif uses the time-series factor for force only

- **Source:** `damping/SecStifDamping.cpp:112–156` and `domain/domain/Domain.cpp:2154–2178`.
- **Effect:** The optional time-series factor scales the secant damping force. It has no effect on the stiffness multiplier. The strict time window applies to both calculations. The domain resets its step size to zero before recording reactions, and the damping force remains whatever the last positive-step evaluation computed.
- **Strut:** Each section point keeps separate trial and committed force histories. The damping force uses the optional time-series factor, and the section tangent uses the unscaled stiffness multiplier. Postcommit reactions use the retained force.
- **Tests:** `strut_parity_elem_shell_asdshellt3_secstif` covers activation and deactivation. `tests/mojo/asd_t3_secstif_response.mojo` checks time-series scaling and independent point histories.

## FSAM revert and the SFI_MVLEM_3D predictor retain the last response

- **Source:** `material/nD/FSAM.cpp:802–817,1183–1199`, `element/mvlem/SFI_MVLEM_3D.cpp:893–915,1633–1655`, and `analysis/integrator/DisplacementControl.cpp:223–253`.
- **Effect:** FSAM revert restores the constituent materials, the interlock history, and the second-crack criterion. Its exposed trial strain, stress, and tangent keep their last values until the next update. DisplacementControl forms its predictor tangent before updating the element. Re-evaluating an already committed strain can change the interlock tangent at the friction limit.
- **Strut:** FSAM restores the same history fields while retaining its last response. The SFI_MVLEM_3D displacement-control predictor reads the existing trial response. Subsequent corrections update the panels.
- **Tests:** `tests/mojo/sfi_mvlem_response.mojo` checks the state after revert. `strut_parity_elem_sfi_mvlem_3d_high_drift` uses UmfPack and compares the full higher-drift cyclic and transient histories. OpenSees BandGeneral and FullGeneral follow a different post-cracking path from UmfPack and ProfileSPD on this model.

## Commands the pinned binary rejects or crashes on

Strut does not implement these. The converter reports them as unsupported.

- **`TripleFrictionPendulumX`:** crashes the pinned 3.8.0 binary.
- **`elastomericBearingUFRP` (2D):** the factory rejects its documented argument list at `-P`.
- **`MinUnbalDispNorm dlambda1 -det`:** without the full positional adaptive arguments, this can segfault. The converter requires the full form before `-det`.
- **`ArcLength`/`ArcLength1`:** the Tcl parser accepts only `s alpha` and rejects the determinant and adaptive options.
- **`DistributedDisplacementControl`, `ParallelDisplacementControl`, `LoadPath`:** rejected by the single-process executable.
- **`ASDShellT3 -damp` with a SecStif factor time series:** the pinned binary recorded all 104 steps and segfaulted during teardown. `damping/SecStifDamping.cpp:69–75,161–167` passes the time-series pointer to every copy and deletes it in the destructor. Strut evaluates the factor by its time-series index. The standalone section test covers this option.
- **`TensionOnly`:** registered only for Python. The Tcl interpreter rejects it, so Strut tests it against hand-derived strain histories.

## Adding an entry

When parity work turns up OpenSees behavior that looks wrong, match it in Strut anyway unless it crashes or cannot be matched. Then add an entry here with the source location, the effect, what Strut does, and the affected cases. Keep the full measurements in the case's `disabled_reason` and refer to the case from here.
