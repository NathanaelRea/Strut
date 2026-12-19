# Possible OpenSees bugs

Strut matches the pinned OpenSees 3.8.0 behavior, including behavior that looks wrong, so step parity stays a usable check. This file is the one place to record that behavior for OpenSees Tcl. Behavior that only the OpenSeesPy wheel or its Python interpreter shows goes in [openseespy-bugs.md](openseespy-bugs.md). Line numbers refer to the source in `docs/agent-reference/OpenSees/SRC/`.

Each entry gives the source location, the effect, what Strut does, and where it shows up in tests. "Reproduced" means Strut copies the behavior. "Disabled" means the parity case is switched off and its `disabled_reason` has the measured difference.

The [independent verification probes](research/verification-probes.md) give runnable checks for JankowskiImpact, BWBN, Hardening, nested Parallel sections and TriSurfaceLoad. The [verification proposal](research/independent-verification.md) explains how to assess other entries while preserving compatibility.

## FullGenLapack normalizes coupled mass with mass row sums

- **Source** `system_of_eqn/eigenSOE/FullGenEigenSolver.cpp:214–253`.
- **Effect** The normalization loop multiplies every entry in a mass matrix row by that row's eigenvector component. For coupled mass matrices the resulting vector can have a different mass norm from `phi^T M phi`.
- **Strut** Uses the same component in the normalization loop for explicit `eigen -fullGenLapack` requests when LAPACK is available.
- **Cases** Example3 and Example4 use explicit FullGenLapack with nodal diagonal mass, where this loop gives the usual normalization.

## FullGenLapack divides by a zero modal mass

- **Source** `system_of_eqn/eigenSOE/FullGenEigenSolver.cpp:193–259` and `tcl/commands.cpp:5833–5861`.
- **Effect** OpenSees returns `DBL_MAX` and warns when a requested eigenvalue is numerically undetermined or infinite. Its normalization divides by the square root of zero for a zero-mass mode, giving nonfinite components. The Tcl command can overrun its result buffer when it formats `DBL_MAX` in fixed-point notation.
- **Strut** Returns the same eigenvalue sentinel, diagnostic, and normalized components. The Tcl formatter has space for the fixed-point representation.
- **Tests** `test_full_gen_lapack_returns_infinite_mode_for_zero_mass` checks both eigenvalues and the warning for a system with one massless equation. The pinned Tcl executable returned `1.0` and `DBL_MAX` with mode shapes `[1, 0]` and `[NaN, Inf]` before crashing on this model.

## Drift recorder ignores the `-load` alias for `-time`

- **Source:** `recorder/TclRecorderCommands.cpp:313`, `:1134–1142`, and `:1623–1643`.
- **Effect:** Tcl node and element recorders accept both flags. The drift recorder silently ignores `-load` and writes only the response columns.
- **Strut:** follows the same flag behavior for Tcl recorder files.
- **Tests:** `test_tcl_recorder_output.py` compares both flags against OpenSees 3.8.0 in staged and live mode.

## SectionAggregator substitutes finite flexibility for zero trial stiffness

- **Source** `material/section/SectionAggregator.cpp:530–559`.
- **Effect** A perfectly plastic addition keeps its zero tangent, but the force-based element receives a flexibility of `1e14` for that addition and can keep iterating through a plastic plateau.
- **Strut** Uses the same flexibility in the 2D force-based beam compatibility iteration.
- **Tests** The `elastic-pp` cases in `test_aggregator_cantilever` compare base reactions and section responses. The displacement-based cases continue past yield, while the force-based ones cover the singular tangent described below.

## OpenBLAS kernel dispatch changes plastic-hinge convergence

- **Source** `system_of_eqn/linearSOE/bandGEN/BandGenLinLapackSolver.cpp:109–139` and `system_of_eqn/linearSOE/fullGEN/FullGenLinLapackSolver.cpp:111–129`. The locked OpenSees Tcl 3.8.0 conda-forge package is a CMake Release build with GCC 15.3. It links OpenBLAS 0.3.34 built with OpenMP, LAPACK, and dynamic CPU kernel dispatch. The three-equation cantilever reaches `dgbsv → dgbtrf → dgbtf2 → dger → daxpy`. With `OPENBLAS_CORETYPE=Haswell`, the two-entry update uses separate multiply and add instructions. The Haswell kernel only fuses complete 16-entry blocks for this unit-stride update. The Cooperlake kernel fuses the short update too. `DisplacementControl::update` calls the C++ `Vector::addVector` loop, which uses separate multiply and add instructions in the same executable (`analysis/integrator/DisplacementControl.cpp:330–336`, `matrix/Vector.cpp:253–281`).
- **Effect** With an ElasticPP moment addition, OpenSees `BandGeneral` running Haswell stops at the first plastic step. It commits 33 steps for the standalone Aggregator and 66 for the elastic-base Aggregator, both ending at a base moment of 990. With Cooperlake it completes 100 steps at a base moment of 1000. `FullGeneral` stops at first yield with either kernel.
- **Strut** Uses separate multiply and add operations for band elimination and displacement corrections across models. Live Tcl matches the Haswell reference through the last committed step. Forced staged Tcl commits one additional step before nonconvergence, recording 34 or 67 steps and ending at a base moment of 1000.
- **Tests** The `elastic-pp` force-based cases in `test_aggregator_cantilever` pin Haswell. The six staged comparisons verify the common recorder prefix and mark the measured extra step as an expected failure.

## Displacement-based 2D beam columns leave aggregated shear inactive

- **Source** `element/dispBeamColumn/DispBeamColumn2d.cpp:665–674` assigns section strains for P and Mz and sets the remaining strains to zero.
- **Effect** A Vy addition receives zero strain even when the beam carries transverse force. Its force and deformation still appear in the section recorders after the base responses.
- **Strut** Uses the same kinematics and response order.
- **Tests** `strut_parity_elem_disp_beam_column2d_fiber_aggregator_cycle` cycles the cantilever and compares the inactive shear slot alongside the fiber responses.

## A nested SectionAggregator can lose a base response

- **Source** `material/section/SectionAggregator.cpp:212–217, 270–274, 539–546`. The inner and outer matrices from `getSectionFlexibility` share storage and can have different strides.
- **Effect** When the base is itself an Aggregator with elastic `P` and `Mz` and the outer Aggregator adds `Steel01` in `Mz`, the pinned Tcl force-based cantilever reports zero force for the base `Mz` slot. Its final base moment is 1126.18, as if only one `Mz` response were present.
- **Strut** Reproduces the overlapping matrix copy in the 2D beam's section tangent and flexibility.
- **Tests** `test_nested_aggregator_cantilever` checks both moment slots step by step.

## A padded Tcl nodal load fails only when applied

- **Source** `modelbuilder/tcl/TclModelBuilder.cpp:1684–1696`, `domain/node/NodalLoad.cpp:123–139`, and `domain/node/Node.cpp:937–944`.
- **Effect** The legacy Tcl `load` command sizes the load vector from its arguments. A six-entry load on a three-DOF node is accepted when defined and discarded during analysis, which leaves the Ex2b displacement-control step without a lateral reference load.
- **Strut** The parity harness truncates the published Ex2b load vector to three entries before either engine runs, so both perform the pushover.
- **Cases** `opensees_example_ex2b_canti2d_inelasticsection_push`.

## Reliability start-point file uses its last number for every variable

- **Source:** `reliability/tcl/TclReliabilityBuilder.cpp:3581–3611` and `interpreter/OpenSeesReliabilityCommands.cpp:1684–1725`.
- **Effect:** `startPoint -file` counts numeric values, then attempts to rewind the stream without clearing its failure flag. The second pass retains the final parsed number and sets it as the starting value of each random variable.
- **Strut:** validates the number of entries and uses the final parsed value for each variable, while leaving current variable values alone until an analysis runs.
- **Tests:** `test_python_stochastic_selectors_control_samples` compares seeded samples from two random variables and a start-point file with distinct values.

## Late imposed motions leave a numbered Transformation displacement fixed

- **Source** `interpreter/OpenSeesPatternCommands.cpp:1179–1192` adds imposed motions directly to the load pattern. `domain/domain/Domain.cpp:844–855` only invalidates the domain for SPs already present when the pattern is registered. The Transformation handler collects SPs when it numbers the domain (`analysis/handler/TransformationConstraintHandler.cpp:132–160,215–230`). `domain/constraints/ImposedMotionSP.cpp:118–141` applies trial velocity and acceleration directly.
- **Effect** When the Transformation handler already numbered the domain for `initialize`, `eigen`, or `analyze`, a late imposed motion on a fixed DOF changes velocity and acceleration while displacement stays fixed. Recreating the analysis after inserting the motion lets Transformation impose displacement as well.
- **Strut** Tracks the motions present when the handler numbered the domain. Earlier motions drive displacement, while later motions on fixed DOFs update only the support rates until the analysis is recreated. Failed steps restore the accepted support displacement, velocity, and acceleration for node queries, which read committed values in OpenSees.
- **Tests** `test_python_transformation_support_motion_after_transient_step` checks late insertion with and without rebuilding the analysis. It covers an absent or empty pattern, a predeclared ground motion and a pattern containing both early and late imposed motions. `test_python_transformation_support_motion_after_gravity` exercises displacement and acceleration input after static gravity, including a failed first step.

## Newton ignores unrecognized arguments

- **Source** `tcl/commands.cpp:3852–3853` and `analysis/algorithm/equiSolnAlgo/NewtonRaphson.cpp:54–92`.
- **Effect** The factory scans all arguments without an error for unknown words. The RW-A15 wall restores ordinary Newton with `algorithm Newton 500 1`. Neither number changes the convergence test.
- **Strut** Ignores unrecognized words and honors `-initial` and `-Initial` among them. Recognized tangent modes without an implementation still report an error.
- **Tests** `test_newton_ignores_unrecognized_retry_arguments` checks the iteration count after yielding. `opensees_wall_sfi_mvlem_rw_a15_p10_s78` exercises the retry in Tcl.

## Newton exposes an uninitialized iteration count before the first solve

- **Source:** `analysis/algorithm/equiSolnAlgo/NewtonRaphson.cpp:95–116`, `:158`, and `:255–258`. ModifiedNewton has the same behavior in `analysis/algorithm/equiSolnAlgo/ModifiedNewton.cpp:88–102`, `:157`, and `:234–237`.
- **Effect:** The constructor leaves the iteration count uninitialized. Calling `numIter` after replacing the algorithm and before solving can return arbitrary integers from recycled storage.
- **Strut:** starts the count at zero and reports the measured count once the algorithm runs.
- **Tests:** `test_analysis_counters_tcl` compares the counters of completed steps and uses KrylovNewton to verify the deterministic pre-solve count after replacing an algorithm.

## ModifiedNewton reads only the first option and can keep a latch for a replaced system

- **Source** `analysis/algorithm/equiSolnAlgo/ModifiedNewton.cpp:52–84, 127–145, 190–196`, `tcl/commands.cpp:2453–2491, 3680–3815, 3872–3882`, `interpreter/OpenSeesCommands.cpp:406–447, 582–592, 834–844, 1882–1883`, `analysis/analysis/StaticAnalysis.cpp:464, 510`, `system_of_eqn/linearSOE/profileSPD/ProfileSPDLinSOE.cpp:241–245`, and `system_of_eqn/linearSOE/umfGEN/UmfpackGenLinSOE.cpp:95`.
- **Effect** The pinned Tcl and Python builds recognize `-factoronce` and `-FactorOnce` as the first option. They silently ignore `-factorOnce`. A first `-initial`, `-secant`, or `-hall` selects that tangent policy and leaves factor-once disabled. A first factor-once flag selects the current tangent regardless of later options. Hall takes explicit coefficients only when exactly two arguments follow it.
- **Effect** Once tangent assembly succeeds, the algorithm skips it on subsequent steps and calls to `analyze`. A failed convergence test clears the latch. Replacing the algorithm creates a fresh latch. Replacing only the linear system leaves the latch set, so the next solve can see an empty matrix and fail, as with `ProfileSPD`.
- **Effect** A new analysis object resizes the SOE before its first step, and so does an OpenSeesPy `numberer`. The resize zeroes the matrix of every SOE except UmfPack, which keeps its values, and the latch stays set. Tcl creates a new analysis object only when the analysis type changes. OpenSeesPy replaces it on every `analysis` call. A Tcl `numberer` or `constraints` command only stores the object for the next analysis, and OpenSeesPy refuses a new handler once an analysis exists, so neither touches the factored tangent.
- **Strut** Applies the same option order and latch lifetime. It reuses the active SOE when available and drops it when the system is replaced or a resize would zero it. DisplacementControl's predictor can replace the active tangent before the algorithm decides whether to assemble.
- **Tests** `strut_parity_analysis_modified_newton_factoronce`, `strut_parity_analysis_modified_newton_initial_first`, `strut_parity_analysis_modified_newton_hall_first`, `strut_parity_analysis_modified_newton_hall_last`, `strut_parity_analysis_modified_newton_factoronce_numberer`, `strut_parity_analysis_modified_newton_factoronce_static_transient`, `strut_parity_analysis_modified_newton_factoronce_static_transient_umfpack`, and `test_modified_newton_factor_once.py`.

## Static ModifiedNewton secant can read an earlier element tangent

- **Source** `analysis/integrator/StaticIntegrator.cpp:66–84` and `analysis/fe_ele/FE_Element.cpp:118–138`. The static integrator has no branch for `CURRENT_SECANT`. Each FE element's tangent scratch is shared with other elements of the same local size.
- **Effect** A fresh load-control analysis can have a zero secant tangent. After another algorithm has formed a tangent, `-secant` can read that earlier scratch. A trailing `-factoronce` has no effect in either situation.
- **Strut** Reproduces the fresh zero tangent and uses the predictor's tangent scratch during displacement control. Load control does not carry FE scratch across algorithm replacements. On the spring in `strut_parity_analysis_modified_newton_factoronce`, replacing the algorithm with `ModifiedNewton -secant -factoronce` after three steps advances OpenSees to load factor 32. Strut reports failure at the last committed load factor of 24.
- **Tests** `test_python_secant_first_does_not_enable_factor_once` covers the fresh load-control case.

## System-vector inspection can exit before equation numbering

- **Source:** `system_of_eqn/linearSOE/bandGEN/BandGenLinSOE.cpp:474–493`.
- **Effect:** A SOE object can already exist before its vectors are allocated. `printB` then reaches `getB` with a null vector and terminates the process. OpenSeesPy `printX` can terminate through the corresponding `getX` call.
- **Strut:** returns an empty result before numbering so the caller can continue building the analysis.
- **Tests:** `test_static_soe_tcl` and `test_static_soe_python` compare initialized system responses.

## ElasticIsotropicThermal ignores density supplied without expansion

- **Source:** `material/nD/ElasticIsotropicMaterialThermal.cpp:62–105`.
- **Effect:** The factory reads two numbers when given only modulus and Poisson ratio or those two numbers plus density. In the latter form, it ignores the density token and leaves density at zero. Supplying both density and thermal expansion enables the four-number form. Only that form with exactly one extra token recognizes a softening option.
- **Strut:** follows the same argument-count behavior for both Tcl spellings.
- **Tests:** `strut_parity_geo_nd_thermal_plate_material` exercises the ignored density token and the full argument form.

## Five-pair shell thermal loads use uninitialized temperature data

- **Source:** `domain/load/ShellThermalAction.cpp:57–68`.
- **Effect:** The five-pair constructor writes the supplied values into even array indices. Its interpolation loop then overwrites those even indices using uninitialized odd entries. The final iteration also reads one element past each array. A process can complete with a temperature profile unrelated to the five pairs.
- **Strut:** accepts the deterministic two- and nine-pair forms. The five-pair form reports an unsupported argument count.
- **Tests:** `strut_parity_geo_shell_mitc4_thermal_plate_fiber` and `strut_parity_geo_shell_mitc4_thermal_layered` exercise the direct two- and nine-pair profiles.

## ShellMITC4Thermal applies separate thermal forces for the first two calls

- **Source:** `element/shell/ShellMITC4Thermal.cpp:901–912`, `:1532–1547`, and `:1648`. The initial section resultants are computed in `material/section/MembranePlateFiberSectionThermal.cpp:460–471` and `material/section/LayeredShellFiberSectionThermal.cpp:479–497`.
- **Effect:** The first two element residual and tangent calls after applying a temperature profile retain the previous material strain and subtract a thermal membrane and bending resultant. The homogeneous plate estimates these resultants from the endpoint temperatures, including a fixed expansion coefficient. The layered plate uses the change in its integrated modulus times thermal elongation and thickness. Later calls use mechanical strain minus thermal elongation.
- **Strut:** stores the section's thermal resultants and remaining calls at each Gauss point and applies the same phase distinction. A sweep that forms the tangent counts as two calls and a force-only sweep as one. Iterations that keep their tangent skip forming a new one, except in models with thermal shell sections (`AssemblyModel.state_counts_tangent_sweeps`), whose call counts therefore stay as they were before that skip.
- **Tests:** the thermal ShellMITC4 parity fixtures load both thermal section forms with Newton iteration.

## BWBN reports a tangent inconsistent with its residual derivative

- **Source:** `material/uniaxial/BWBN.cpp:133–155` and `:190–216`.
- **Effect:** The tangent formula subtracts the pinching derivative with respect to strain without multiplying it by the strain increment. The material also keeps its trial response when `revertToLastCommit()` is called.
- **Strut:** follows the pinned tangent expression and retains the trial response after reversion.
- **Tests:** `strut_parity_material_bwbn` exercises a cyclic displacement protocol through the pinching and energy terms.

## DegradingPinchedBW reports a tangent from the last Newton update

- **Source:** `material/uniaxial/DegradingPinchedBW.cpp:124–253` and `:301–306`.
- **Effect:** The trial tangent combines the last Newton evaluation's residual, derivative and damage derivatives with the updated root. The damage derivative gives the peak-strain term a contribution only when the positive trial strain equals the stored absolute peak. Reverting restores only the trial peak.
- **Strut:** follows this tangent and restores only the peak on a rejected trial.
- **Tests:** `strut_parity_material_degrading_pinched_bw` exercises both signs through cyclic damage and pinching.

## Trilinwp flexure shadows the member that sets the last backbone rotation

- **Source:** `material/uniaxial/Trilinwp.cpp:179–269` and `material/uniaxial/Trilinwp2.cpp:188–276`.
- **Effect:** Each flexure branch declares a local `duct` and then computes the last backbone rotation using the uninitialized member. Allocator contents can change the response after yield. A zero last rotation makes the backbone plateau begin immediately after yield. Both factories also interpret the strain-rate argument as their axial force.
- **Strut:** reproduces the zero-rotation behavior observed in the pinned builds and passes the supplied rate into the axial-force-dependent backbone law.
- **Tests:** `strut_parity_material_trilinwp` exercises both factories through cyclic pinching. `test_trilinwp_materials.py` compares both flexural loading directions up to yield across the axial-force branches and checks post-yield cycling at loads that retain the initialized last rotation.

## AxialSp spring reversals can retain changes from rejected trials

- **Source:** `material/uniaxial/AxialSp.cpp:149–431` and `:459–481`, and `material/uniaxial/AxialSpHD.cpp:162–625` and `:654–676`.
- **Effect:** These laws advance their existing trial stage on each call. Returning to the last commit restores the stage and response, while the reversal coordinates and intersection points remain as last calculated.
- **Strut:** retains the same reversal data and records the material response produced by the accepted step.
- **Tests:** `strut_parity_material_axial_sp_simple` and `strut_parity_material_axial_sp_hardening` cycle through compression and tensile yield, including the additional hardening branch.

## SteelFractureDI uses different damage comparisons for state and reporting

- **Source:** `material/uniaxial/SteelFractureDI.cpp:317–423`, `:531–598`, and `:929–938`.
- **Effect:** The material enters the fractured branch at damage greater than or equal to its limit. The failure recorder reports one only after damage strictly exceeds the limit. The closure force remains in the trial state when the other closure coordinates are restored. Reverting also copies the committed zero-force coordinate into the compression-yield coordinate.
- **Strut:** follows both comparisons and preserves the pinned trial closure state.
- **Tests:** `strut_parity_material_steel_fracture_di` records stress, tangent, damage and failure through initial fracture and repeated compression closure.

## ConcreteD reports an initial zero trial tangent

- **Source:** `material/uniaxial/ConcreteD.cpp:80–98`, `:119–140`, and `:313–329`.
- **Effect:** The constructor initializes the trial tangent to zero although the committed and initial tangents equal the elastic modulus. On the damaged tensile envelope the tangent uses the unreduced tensile damage in its first term, whereas the stress includes compression damage. Reverting restores the stress and tangent but leaves the last trial strain.
- **Strut:** reproduces the initial tangent distinction, the tensile expression and the trial strain left on reversion.
- **Tests:** `strut_parity_material_concrete_d` exercises default and explicit recovery parameters through compression and tension cycles.

## ConcretewBeta can report a beta that does not reduce the current stress

- **Source:** `material/uniaxial/ConcretewBeta.cpp:225–250`, `:507–510`, and `:621–634`.
- **Effect:** The material stores and reports the transverse factor after an axial update, while the stress update uses a factor of one when the committed stress is nonnegative. The confined compression branch scales its stress by beta and evaluates its tangent without beta. An unchanged axial strain returns the previous beta even if transverse strain changed.
- **Strut:** preserves the recorded beta, the effective stress factor and the confined tangent.
- **Tests:** `strut_parity_geo_concrete_beta_truss2` applies three transverse strain histories and records beta, stress and tangent through axial unloading and reloading.

## Bearings keep the plastic displacement of a rejected trial

- **Source:** `element/elastomericBearing/ElastomericBearingPlasticity2d.cpp:459–470` and `:375`. The same pattern is in `ElastomericBearingPlasticity3d.cpp:502–503`/`:402`, `frictionBearing/FlatSliderSimple2d.cpp:516`/`:384`, `FlatSliderSimple3d.cpp:568–569`/`:426`, `SingleFPSimple2d.cpp:549`/`:402`, `SingleFPSimple3d.cpp:608–609`/`:443`, `RJWatsonEQS2d.cpp:561`/`:418`, `RJWatsonEQS3d.cpp:630–631`/`:477`, and `FPBearingPTV.cpp:881–882`/`:550`.
- **Effect:** `update()` computes the trial force from the committed plastic displacement, `ubPlasticC`. Only the plastic branch writes the trial value, `ubPlastic`. The elastic branch ("no updates required") leaves it alone, and `revertToLastCommit()` does not reset it. Suppose one Newton or line-search trial yields and a later elastic trial in the same step converges. `commitState()` then copies the rejected trial's plastic displacement into `ubPlasticC`. The step's forces are right, but the elastic origin of the hysteresis loop moves. The shift lasts until the bearing yields again. The fix is `ubPlastic = ubPlasticC` in the elastic branch.
- **Strut:** reproduced in `src/mojo/elements/elastomeric_bearing_plasticity.mojo` and `src/mojo/elements/sliding_bearing.mojo`. `BearingHistory.commit()` in `src/mojo/elements/bearing_state.mojo` commits `internal` as is.
- **Tests:** the `strut_parity_elem_elastomeric_plasticity_*`, `_flat_slider_*`, `_single_fp_*`, and `_rj_watson_*` cases pass with the behavior reproduced.

## ASDShellQ4 does not update Rayleigh committed stiffness

- **Source:** `element/shell/ASDShellQ4.cpp:991–1021` commits the sections and damping without calling `Element::commitState()`. `element/Element.cpp:185–197` stores the tangent when `betaKcomm` is activated.
- **Effect:** `betaKcomm` damping continues to use the stiffness captured on activation.
- **Strut:** retains the captured corotational ASDShellQ4 contribution in the transient Rayleigh matrix.
- **Tests:** `strut_parity_elem_shell_asdshellq4_corot_beta_k_comm` activates the coefficient after a static displacement history and follows it with a transient stage.

## ASDShellT3 keeps the tangent captured by Rayleigh damping

- **Source:** `element/shell/ASDShellT3.cpp:803–827` does not call `Element::commitState()`. The base class captures the tangent on activation in `element/Element.cpp:185–197`.
- **Effect:** `betaKcomm` keeps using the stiffness captured on activation.
- **Strut:** retains the captured ASDShellT3 contribution in the transient Rayleigh matrix.
- **Tests:** the transient segment of `strut_parity_elem_shell_asdshellt3_reduced` applies `betaKcomm`.

## ShellNLDKGQ initial stiffness uses a transposed rotation

- **Source:** `element/shell/ShellNLDKGQ.cpp:942–962`. `getInitialStiff()` fills the global-to-local matrix with the basis vectors as columns. The residual and current tangent use rows, at `:1602–1622`.
- **Effect:** after cyclic loading, `betaKinit` damping is applied in the inverse frame.
- **Strut:** transposes the transformation for the initial-stiffness matrix and uses the current-frame transformation for the residual and tangent.
- **Tests:** `strut_parity_elem_shell_nldkgq_nonlinear` exercises cyclic loading followed by Newmark response with `betaKinit` damping.

## PressureDependMultiYield02 has no zero-increment guard on load reversal

- **Source:** `material/nD/soil/PressureDependMultiYield02.cpp:830–836` and `:2085–2097`.
- **Effect:** with a zero strain increment, such as a hold step, roundoff around 1e-16 can make `(trialStress - currentStress)` look like a load reversal. That resets the active yield surface to the elastic one. The result depends on roundoff. Perturbing the loads by one ULP, or switching between RCM and Plain numbering, changes the OpenSees path.
- **Strut:** reprojects stress and tests for reversal before checking for a zero increment. When the reconstructed stress lies on the unloading side, the trial surface resets to zero even though the committed strain is unchanged.
- **Tests:** the material-point regression replays a stationary Gauss point from `strut_parity_pdmy02_quad9up_compliant_column` and checks its stage-entry tangent. The column uses a tighter Newton convergence test through plastic gravity and shaking because roundoff can still change the Newton path among integration points. The strict `strut_parity_geo_pdmy02_column_plastic_gravity` and `strut_parity_geo_pdmy02_column_plastic_gravity_loose` cases exercise stage entry with tight Newton and loose KrylovNewton tests respectively. BandGeneral uses eight logical lanes for the reduction so the stress carried into the reversal test is independent of the CPU SIMD width. Both `strut_parity_geo_pdmy02_plastic_hold_bifurcation` and `strut_parity_geo_pdmy02_single_brick` check every global recorder row at strict tolerances. Both strictly replay the recorded OpenSees integration-point stress on its prescribed nodal displacement history.

## PressureDependMultiYield02 and 03 retain damage from discarded trials

- **Source** `material/nD/soil/PressureDependMultiYield02.cpp:819–829,942–945,2235–2264,2354–2356` and `material/nD/soil/PressureDependMultiYield03.cpp:872–886,998–1001,2377–2406,2496–2498`.
- **Effect** The plastic stress calculation restores the committed phase transformation zone history while preserving the most recently evaluated damage. A contraction trial can change damage before a later dilation trial uses it to accumulate maximum dilative strain. `revertToLastCommit` also leaves the damage available to the next trial.
- **Strut** Retains trial damage when restoring the other phase transformation zone variables.
- **Tests** `test_pdmy02_rejected_trial_preserves_damage` checks trial replacement and an explicit revert. `opensees_example_effective_stress_column` exercises the resulting stress change during the shaking phase.

## ArcLength1 adds a scalar to a vector before a dot product

- **Source:** `analysis/integrator/ArcLength1.cpp:168`, `(*deltaUstep)^(*deltaUhat) + alpha2*deltaLambdaStep`. In C++, `^` binds looser than `+`, so this evaluates as `deltaUstep ^ (deltaUhat + alpha2*deltaLambdaStep)`. The scalar is added to every entry of `deltaUhat`.
- **Effect:** the corrector's denominator differs from the published method whenever `alpha != 0`.
- **Strut:** reproduced.
- **Tests:** `strut_parity_analysis_arc_length1_line_search_probe` and the other `ArcLength1` cases pass.

## ElasticTimoshenkoBeam3d factory diagnostic swaps the inertias

- **Source:** `element/elasticBeamColumn/ElasticTimoshenkoBeam3d.cpp:119`
  advertises `Iz Iy`. The positional arguments go directly to a constructor
  that takes `iy iz` at lines 174 and 182.
- **Effect:** Following the diagnostic swaps the bending inertias.
- **Strut:** Reads and emits the executable's `Iy Iz` order.
- **Tests:** `strut_parity_elem_elastic_timoshenko_3d` uses unequal inertias
  and transverse loading in both bending planes.
- **Builder test** `test_timoshenko_beam_3d_uses_factory_inertia_order`.

## ElasticTimoshenkoBeam counts uniform excitation twice

- **Source:** `element/elasticBeamColumn/ElasticTimoshenkoBeam2d.cpp:614–629`
  and `ElasticTimoshenkoBeam3d.cpp:631–645`.
- **Effect:** The inertia-inclusive residual subtracts the stored
  `-M R a_g` load again after calling the global resisting-force method.
  The global force recorder includes one copy and the local recorder includes none.
- **Strut:** Reproduces the residual and recorder behavior for lumped and
  consistent mass.
- **Tests:** `strut_parity_elem_elastic_timoshenko_mass_2d` and
  `strut_parity_elem_elastic_timoshenko_consistent_mass`.

## elasticForceBeamColumn omits element loads from basic compatibility

- **Source:** `element/forceBeamColumn/ElasticForceBeamColumn2d.cpp:450–465`
  and `ElasticForceBeamColumn3d.cpp:433–446`. The 3D local recorder also
  leaves its fixed-end reactions zero at lines 1364–1373.
- **Effect:** Element loads affect global support reactions and section
  deformations. They contribute no load-induced basic end forces. The
  3D local recorder omits the fixed-end reactions.
- **Strut:** Reproduces the displacement-only basic solve and the recorder behavior.
- **Tests:** `strut_parity_elem_elastic_force_beam_column_2d` and
  `strut_parity_elem_elastic_force_beam_column_3d`.

## elasticForceBeamColumn3d drops the force terms in its tangent

- **Source:** `element/forceBeamColumn/ElasticForceBeamColumn3d.cpp:333–364`.
- **Effect:** The geometric transformation gets zero basic forces when it
  forms the tangent. The resisting force still uses the actual basic forces.
- **Strut:** Reproduces the zero-force tangent in 3D and uses the current
  basic forces for the 2D tangent.
- **Tests:** `strut_parity_elem_elastic_force_beam_column_3d`.

## elasticForceBeamColumn skips element-mass uniform excitation

- **Source:** `element/forceBeamColumn/ElasticForceBeamColumn2d.cpp:675–698`
  and `ElasticForceBeamColumn3d.cpp:691–713`.
- **Effect:** The inertial unbalance contribution is commented out.
  Element mass still contributes to trial-acceleration inertia.
- **Strut:** Keeps the element mass in the mass matrix and skips its
  uniform-excitation load.
- **Tests:** `strut_parity_elem_elastic_force_beam_column_mass` combines nodal
  and element mass under uniform excitation.

## elasticForceBeamColumn3d reverses the Vz contribution of element loads

- **Source:** `element/forceBeamColumn/ElasticForceBeamColumn3d.cpp:611–613`,
  `:654–656`, and `:671–673`.
- **Effect:** The section's Vz load term has the opposite sign from the
  corresponding term in ForceBeamColumn3d. The section deformation and
  force recorders reflect that difference.
- **Strut:** Reproduces the sign used by the elastic force element.
- **Tests:** `strut_parity_elem_elastic_force_beam_column_3d`.

## mixedBeamColumn in 2D ignores two-dimensional beam point loads

- **Source:** `element/mixedBeamColumn/MixedBeamColumn2d.cpp:1055–1092`.
- **Effect:** The 2D implementation checks for a 3D load tag and leaves the
  load and reaction accumulators unchanged for a 2D point load.
- **Strut:** Reproduces the ignored load for the mixed element.
- **Tests:** `strut_parity_elem_mixed_beam_column_2d` applies a point load
  alongside an active uniform beam load.

## mixedBeamColumn in 2D uses different axial strain and derivative terms

- **Source:** `element/mixedBeamColumn/MixedBeamColumn2d.cpp:1545–1548`
  and `:1612–1614`. The 3D strain expression includes the corresponding
  quadratic term at `MixedBeamColumn3d.cpp:1732`.
- **Effect:** The 2D compatible axial strain omits the quadratic axial term,
  while its force projection and tangent use a derivative containing that term.
- **Strut:** Reproduces the 2D strain and derivative independently.
- **Tests:** `strut_parity_elem_mixed_beam_column_geom_2d`.

## ElasticForceBeamColumn advertises and ignores `-cmass`

- **Source:** `element/forceBeamColumn/ElasticForceBeamColumn2d.cpp:83–112`
  and `:530–541`, and `ElasticForceBeamColumn3d.cpp:83–112` and
  `:522–535`.
- **Effect:** The factory advertises `-cmass` but parses only `-mass`.
  The mass methods always return lumped translational mass. Pinned Tcl
  runs with `-cmass` or `-cMass` produced the same histories as the
  default.
- **Strut:** Accepts both spellings and uses lumped mass.
- **Tests:** `strut_parity_elem_elastic_force_beam_column_mass`.
- **Builder test** `test_elastic_force_beam_ignores_consistent_mass`.

## Tcl spells Newton–Cotes beam integration `NewtoCotes`

- **Source:** `modelbuilder/tcl/TclModelBuilder.cpp:1466–1467`, compared with
  `interpreter/OpenSeesBeamIntegrationCommands.cpp:87`.
- **Effect:** The pinned Tcl interpreter accepts `NewtoCotes` and rejects
  `NewtonCotes`. The interpreter API registers the latter spelling.
- **Strut:** The Tcl converter maps `NewtoCotes` to the canonical JSON
  rule `NewtonCotes`. The Tcl exporter emits `NewtoCotes`.
- **Tests:** `strut_parity_elem_mixed_beam_column_newton_cotes`.
- **Builder test** `test_tcl_newto_cotes_integration_alias` checks the accepted Tcl spelling.

## CompositeSimpson uses an inconsistent interval count

- **Source:** `element/forceBeamColumn/CompositeSimpsonBeamIntegration.cpp`,
  `getSectionLocations` and `getSectionWeights`.
- **Effect:** OpenSees divides the unit interval into `(n + 1) / 2`
  parts, advances each interior station by one part, and sets the last
  station to one explicitly. For five points, the fourth and fifth
  stations coincide and the weights sum to (4/3).
- **Strut:** Uses the same station and weight formulas.
- **Tests:** `strut_parity_elem_mixed_beam_column_composite_simpson`.

## MidDistance crashes with one integration point

- **Source:** `element/forceBeamColumn/MidDistanceBeamIntegration.cpp:102–112`.
- **Effect:** The constructor allocates an empty midpoint vector and then indexes it when assigning the two end weights. The pinned Tcl binary exits with SIGSEGV on `beamIntegration MidDistance 1 1 1 .5`.
- **Strut:** Both Tcl front ends assign a single point weight of 1.0.
- **Tests:** The enabled `strut_parity_elem_mixed_beam_column_mid_distance` case uses multiple points.

## MixedBeamColumn3d uses different sections for torsion force and stiffness

- **Source:** `element/mixedBeamColumn/MixedBeamColumn3d.cpp:988–999` and
  `:1067–1090`.
- **Effect:** The update reads torsion force from the first section and
  leaves the torsional tangent taken from the last section.
- **Strut:** Uses each section's torsional rigidity at the corresponding
  point in the update and reports its own force in section recorders.
- **Tests:** `strut_parity_elem_mixed_beam_column_nonuniform_3d`.

## A zeroLength ModIMKPeakOriented hinge adds stiffness to the Newmark damping matrix

- **Source** `element/zeroLength/ZeroLength.cpp:914–967,1051–1074`, `material/uniaxial/ModIMKPeakOriented.cpp:722,744–749` and `analysis/integrator/Newmark.cpp:284–299`.
- **Effect** With Rayleigh damping disabled on the element, `getDamp` adds the material's latest trial stiffness as a damping coefficient. The inertial resisting force has no corresponding velocity term. Enabling Rayleigh damping uses the Rayleigh matrix and resisting force instead.
- **Strut** Adds the material term to Newmark's effective matrix when the hinge has Rayleigh damping disabled. The dynamic residual uses the element's ordinary resisting force.
- **Tests** `strut_parity_geo_zero_length_imk_damping_tangent` checks both settings over two fixed-iteration Newmark steps. `opensees_wall_sfi_mvlem_five_story` uses hinges with the default setting.

## ZeroLengthND reads orientation rows past its 3×3 matrix

- **Source:** `element/zeroLength/ZeroLengthND.cpp:1000–1017`, using
  the column-major indexing in `matrix/Matrix.h:187–216`.
- **Effect:** A 3D material with six components reads indices intended for
  rows 3 through 5 from a matrix with three rows. The first two columns
  alias the following column. The last column reads outside the matrix.
- **Strut:** Reproduces the observed pinned-binary mapping by using those
  aliased entries and zero for the three out-of-allocation values.
- **Tests:** `strut_parity_elem_zero_length_nd_3d` rotates the element
  and exercises the mapped stiffness under cyclic loading.

## ZeroLengthND in 2D shares its third strain row with the optional spring

- **Source:** `element/zeroLength/ZeroLengthND.cpp:1024–1041` and
  `:1063–1074`.
- **Effect:** The 2D uniaxial option replaces the third row's rotational
  coefficient with zero. For an order-three plane-strain material, this
  changes the ND shear mapping as well as defining the spring mapping.
- **Strut:** Applies the same row to both material responses.
- **Tests:** `strut_parity_elem_zero_length_nd_2d` uses a tilted orientation
  and a cyclic uniaxial spring.

## Joint2D arm displacement resets when a retained DOF has a fixity

- **Source:** `analysis/dof_grp/TransformationDOF_Group.cpp:1002–1007` and
  `:1055–1086`, called by `analysis/handler/TransformationConstraintHandler.cpp:456–473`.
- **Effect:** If an arm references a fixed center DOF, the Transformation
  handler overwrites the arm's constrained trial displacement at the start
  of each step using only retained DOFs without an equation number. The
  resulting arm displacement snapshots can reflect the current step
  increment for an otherwise free retained rotation. The center rotation
  and released arm rotation retain their full history.
- **Strut:** The static Transformation reduction resets all controlled rows
  of the arm when any retained equation is fixed. It applies the subsequent
  Newton increments using the same retained degrees of freedom.
- **Tests:** `strut_parity_elem_joint2d_recorders` checks both constrained
  arms as well as the center and released rotation. The large-displacement
  cases exercise the same reset with time-varying arm coefficients.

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
- **Strut:** ShellMITC9 uses point-specific `section N forces` and `section N deformations` recorders. Whole-element section recorder parity is unavailable.
- **Tests:** `strut_parity_elem_shell_mitc9_nonlinear` records the first section through cyclic loading and Newmark response.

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
- **Effect:** nonzero boundary pressure may produce a nonzero resultant on the closed triangle. The Tcl factory accepts incomplete optional load groups at `runtime/commands/modeling/element/plane.cpp:1231–1253`. Strut accepts the default and complete groups.
- **Strut:** reproduces the closing segment and the Tcl argument handling.
- **Tests:** `strut_parity_elem_tri6n_cyclic` uses nonzero pressure on a curved triangle.
- **Builder test** `test_six_node_triangle_load_forms` checks the default and full load groups.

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
- **Strut:** The recorder uses converged panel stresses until the reaction calculation refreshes them. A nonlinear transient read before that refresh uses the reference's inertia projection and Rayleigh terms. The first reaction recorder refreshes the wall response and invalidates the affected entries in the step's element-force cache, so later ordinary and envelope recorders see the refreshed response.
- **Tests:** `strut_parity_elem_sfi_mvlem_3d_cyclic` records global force on both sides of the nodal reaction recorder.

## SFI_MVLEM accumulates the current tangent across calls

Each current-tangent call adds to the existing element matrix, including at unchanged displacement. Forming the initial tangent clears the matrix and overwrites the panels' trial tangents. After `initialize` with `GimmeMCK`, three successive `printA -ret` queries at zero displacement on a two-panel wall produced transverse panel diagonals of 303,188.4, 454,782.6 and 606,376.8 in the pinned Tcl 3.8.0 binary. See `element/mvlem/SFI_MVLEM.cpp:1178–1181,1394–1399,1541–1598`, `material/nD/FSAM.cpp:904–943` and `tcl/commands.cpp:2366–2370`.

Strut now retains the 2D wall tangent across current-stiffness requests. Explicit initialization in live replay seeds the matrix with the initial stiffness. KrylovNewton checks the updated residual before requesting a restart tangent. `test_live_sfi_wall_tangent_accumulates_after_initialization` checks both initialization paths, and `strut_parity_geo_sfi_mvlem_cyclic` checks load reversals. With current-stiffness Rayleigh damping, Newmark requests a separate tangent for the residual, the stiffness term and the damping term. See `analysis/integrator/Newmark.cpp:284–299`, `element/Element.cpp:211–227,327–351` and `element/mvlem/SFI_MVLEM.cpp:1733–1757`. The preloaded `strut_parity_geo_sfi_mvlem_newmark` and the complete `opensees_wall_sfi_mvlem_five_story` histories pass. The first remaining displacement difference in `opensees_wall_sfi_mvlem_rw_a15_p10_s78` occurs at row 26.

## FSAM strain cancellation changes the SteelMPF reversal history

The strain transformation can round a tiny transverse displacement strain to exactly zero under axial preload. SteelMPF counts the first loading excursion differently for exact zero and a nonzero strain, so algebraically simplifying the transformation can change subsequent steel stresses. See `material/nD/FSAM.cpp:1339–1349,1635–1645,2002–2012` and `material/uniaxial/SteelMPF.cpp:419–455`.

Strut's FSAM uses the reference's strain and stress transformations in their original arithmetic order. `test_sfi_wall_recorders_preserve_zero_steel_strain_during_preload` checks the five zero transverse steel responses in the `strut_parity_elem_sfi_mvlem_3d_cyclic` preload.

## ASDShellT3 SecStif uses the time-series factor for force only

- **Source:** `damping/SecStifDamping.cpp:112–156` and `domain/domain/Domain.cpp:2154–2178`.
- **Effect:** The optional time-series factor scales the secant damping force. It has no effect on the stiffness multiplier. The strict time window applies to both calculations. The domain resets its step size to zero before recording reactions, and the damping force remains whatever the last positive-step evaluation computed.
- **Strut:** Each section point keeps separate trial and committed force histories. The damping force uses the optional time-series factor, and the section tangent uses the unscaled stiffness multiplier. The transient domain commit resets the damping step after the surface commit while retaining the force for postcommit reactions.
- **Tests:** `strut_parity_elem_shell_asdshellt3_secstif` covers activation and deactivation. `tests/mojo/asd_t3_secstif_response.mojo` checks time-series scaling and independent point histories.

## FSAM revert and the SFI_MVLEM_3D predictor retain the last response

- **Source:** `material/nD/FSAM.cpp:802–817,1183–1199`, `element/mvlem/SFI_MVLEM_3D.cpp:893–915,1633–1655`, and `analysis/integrator/DisplacementControl.cpp:223–253`.
- **Effect:** FSAM revert restores the constituent materials, the interlock history, and the second-crack criterion. Its exposed trial strain, stress, and tangent keep their last values until the next update. DisplacementControl forms its predictor tangent before updating the element. Re-evaluating an already committed strain can change the interlock tangent at the friction limit.
- **Strut:** FSAM restores the same history fields while retaining its last response. The SFI_MVLEM_3D displacement-control predictor reads the existing trial response. Subsequent corrections update the panels.
- **Tests:** `tests/mojo/sfi_mvlem_response.mojo` checks the state after revert. `strut_parity_elem_sfi_mvlem_3d_high_drift` uses UmfPack and compares the full higher-drift cyclic and transient histories. Under the pinned Haswell kernel, OpenSees UmfPack, BandGeneral and FullGeneral agree at the first post-cracking step. ProfileSPD differs in the third displacement component at node 3 by about `3.38e-9` at that step.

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
- **Builder test** `test_j2_cyclic_bounding_surface_retains_initial_hardening` checks that the argument reaches the built material.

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
- **Builder test** `test_cyclic_liquefaction_double_and_integer_stage_updates` checks both parameter routes before analysis.

## Transformation constraints update affected elements twice

- **Source** `analysis/handler/TransformationConstraintHandler.cpp:258–300,451–481`, `analysis/model/AnalysisModel.cpp:556–587`, and `domain/domain/Domain.cpp:2250–2272`.
- **Effect** The handler updates elements touching constrained nodes when it applies loads. The domain then updates those elements again at the same displacement. In CycLiqCPSP the first trial can change the peak stress ratio used by the second trial.
- **Strut** Runs both CycLiqCPSP trials for transformed elements and reuses the resulting stress and tangent during assembly. Initial load-control application and displacement-control reference formation use only the handler's update.
- **Tests** `strut_parity_geo_cyc_liq_cpsp_quadup` exercises the two updates under coupled axial force and shear displacement control.

## Linear static steps can commit new quad strains with stale soil stresses

- **Source** `SRC/analysis/algorithm/equiSolnAlgo/Linear.cpp:92–142`,
  `SRC/element/fourNodeQuad/FourNodeQuad.cpp:525–545,576–613`,
  `SRC/material/nD/soil/PressureDependMultiYield.cpp:736–752,831–847`,
  and `SRC/material/nD/soil/FluidSolidPorousMaterial.cpp:341–350`.
- **Effect** Linear forms unbalance before the nodal update. FourNodeQuad
  sets the new trial strain during the update, and PressureDependMultiYield
  commits the last evaluated stress. In the MY0 consolidation steps this
  commits zero stress despite nonzero displacement. MY0b then starts its
  porous pressure history with zero initial stress and records negative
  infinity in the pressure ratio column.
- **Strut** Preserves the pre-update soil stress while committing the new
  strain for the elastic-stage PressureDependMultiYield quad under Linear.
- **Cases** `opensees_source_regression_my0a` and
  `opensees_source_regression_my0b` apply Linear consolidation before adding
  Penalty multipoint constraints and running the loading phase.

## FluidSolidPorous shares its atmospheric pressure across wrapper tags

- **Source** `material/nD/soil/FluidSolidPorousMaterial.cpp:28`, `:116`, and `:284–288`.
- **Effect** The last wrapper declaration sets the atmospheric pressure used by every wrapper's excess pressure cap. The tangent still includes the full combined bulk modulus at the cap.
- **Strut** Uses the last declared atmospheric pressure and retains the reference tangent.
- **Tests** `strut_parity_geo_fluid_solid_porous_sspbrickup` verifies the combined bulk modulus and pressure response below the cap.
- **Builder test** `test_fluid_solid_porous_shared_atmospheric_pressure`.

## PySimple2 factory gives the material the PySimple1 class tag

- **Source:** `material/uniaxial/PY/PySimple2.cpp:90`.
- **Effect:** The factory constructs a PySimple2 constitutive object but tags it as PySimple1 for broker-based reconstruction.
- **Strut:** Uses a distinct material tag to select the PySimple2 constitutive parameters. Strut does not use the OpenSees broker.
- **Tests:** `strut_parity_material_py_simple2` exercises local construction and cyclic response. It does not transfer material state through an OpenSees channel.

## PySimple3 divides by the domain increment during a zero-time update

- **Source:** `material/uniaxial/PY/PySimple3.cpp:148–158` and `:201–204`.
- **Effect:** A zero domain increment can make the reported rate and the viscoelastic displacement history nonfinite, even with zero dashpot coefficient. The return-mapping residual has a separate zero-time formula.
- **Strut:** Retains the zero-time residual and IEEE division in the viscoelastic displacement history. The runtime does not expose a PySimple3 strain-rate recorder.
- **Tests:** `strut_parity_material_py_simple3` checks a changing static load factor. `strut_parity_material_py_simple3_transient` checks a nonzero analysis timestep. Neither applies a yielding zero-time update.

## Liquefied springs have order-dependent adjacent soil reads

- **Source:** `material/uniaxial/PY/PyLiq1.cpp:446–625` and `material/uniaxial/PY/TzLiq1.cpp:407–585`.
- **Effect:** The spring groups reads by adjacent element class. If the first element belongs to a class later in the lookup order, its branch clears the contribution already accumulated from the second element.
- **Strut:** Preserves the source's accumulation order and the first-element reset. It also uses the soil trial strain available at the spring's position in the domain update.
- **Tests:** `strut_parity_geo_liq_springs_quad_up` uses two same-class u-p elements. `strut_parity_geo_liq_springs_porous` uses the first-element reset across a `SSPquad` and a plain `quad`.

## Liquefied springs cast a u-p element's material array as an initial-state wrapper

- **Source:** `material/uniaxial/PY/PyLiq1.cpp:486,506,528,548` and the equivalent branches in `TzLiq1.cpp`.
- **Effect:** For a wrapped material at a quadrature point, the lookup casts the element's whole material array to `InitialStateAnalysisWrapper*`. OpenSees 3.8.0 segfaulted when the coupled `quadUP` probe activated the liquefaction stage after eight consolidation steps.
- **Strut:** The initial-state wrapper in this u-p coupling path remains unsupported.
- **Tests:** The active `strut_parity_geo_liq_springs_quad_up` fixture uses bare `PressureDependMultiYield02` material.

## Liquefied spring instances share the most recently constructed source mode

- **Source:** `material/uniaxial/PY/PyLiq1.cpp:74–75,145–169,199–224` and `material/uniaxial/PY/TzLiq1.cpp:44–45,115–134,163–194`.
- **Effect:** A single variable per family selects soil-element or TimeSeries lookup for all instances. Constructing a TimeSeries instance after creating an attached instance made the pinned binary segfault when the attached instance entered liquefaction. This occurred independently for both families.
- **Strut:** Stores the source on each material so an unused TimeSeries definition cannot alter an attached spring.
- **Tests:** Strict attached and TimeSeries cases run independently. A local Strut probe verified byte-for-byte identical attached histories after adding the otherwise unused TimeSeries definition for each family.

## InitialStateAnalysis leaves a freed parameter in the domain

- **Source** `tcl/commands.cpp:8632–8660`, `domain/component/InitialStateParameter.cpp:30–36`, and `domain/domain/Domain.cpp:865–893`.
- **Effect** The Tcl command registers a temporary parameter with tag zero and deletes it while the domain still holds its pointer. The pinned binary segfaulted in the excavation probe when the script ran without the compatibility rewrite.
- **Strut** The Tcl importer records the initial-state transition directly. The excavation harness inserts `remove parameter 0` after each transition in the script used by both engines.
- **Tests** `opensees_example_excavation` reaches and completes the excavation stages with the rewrite.

## InitialStateAnalysis off leaves an active Newmark integrator's history intact

- **Source:** `domain/domain/Domain.cpp:2214–2244` and `analysis/integrator/Newmark.cpp:211–251`.
- **Effect:** The domain reverts its nodes and elements, but Newmark keeps its own displacement, velocity, and acceleration vectors. A continuing transient analysis and a new analysis after `wipeAnalysis` therefore use different predictor histories.
- **Strut:** The reset captures the SSPquadUP wrapper offset and restarts element history. It preserves Newmark's kinematic vectors when the imported Tcl script continues the active integrator.
- **Tests:** `strut_parity_geo_liq_springs_sspquadup_wrapper_higher_order` continues Newmark after reset. `strut_parity_geo_liq_springs_sspquadup_wrapper_restart` recreates it. Both compare attached spring trajectories, effective stress, and pore pressure.

## SSPquadUP silently ignores incomplete optional argument groups

- **Source:** `element/UWelements/SSPquadUP.cpp:75–89,112–130`.
- **Effect:** The factory reads optional data only when exactly two or six tokens follow the required parameters. A lone token, even a nonnumeric token, leaves the body accelerations and side pressures at zero.
- **Strut:** Both Tcl front ends use the same argument-count rule.
- **Tests:** The enabled `strut_parity_geo_sspquadup_cyclic` case supplies all six optional values.
- **Builder test** `test_ssp_quad_up_optional_groups`.

## SSPquadUP lower-side pressure is applied to a pore-pressure DOF

- **Source:** `element/UWelements/SSPquadUP.cpp:1318`.
- **Effect:** the lower edge's contribution to the second node's vertical force is written to local index 2, the first node's pore-pressure DOF.
- **Strut:** reproduced in the u-p quadrilateral assembly cache.
- **Tests:** `strut_parity_geo_sspquadup_cyclic` applies lower-side pressure with the first pore-pressure DOF free.

## SSPquadUP suppresses pressure mass when solid density is zero

- **Source:** `element/UWelements/SSPquadUP.cpp:491–513`.
- **Effect:** a density of zero discards pressure compressibility and stabilization along with the solid mass.
- **Strut:** reproduced.
- **Tests:** the nonlinear cyclic case has positive solid density.

## SSPquadUP's stabilization mapping has four unused columns

- **Source:** `element/UWelements/SSPquadUP.cpp:1133,1207` and `matrix/Matrix.cpp:944–947`.
- **Effect:** the 2-by-12 mapping is passed to a triple product that writes an 8-by-8 matrix. The release build uses the first eight columns. Builds with `_G3DEBUG` reject the dimension mismatch and leave the stabilization matrix zero.
- **Strut:** computes the release build's eight-column product.
- **Tests:** `strut_parity_geo_sspquadup_cyclic` exercises solid stabilization on a distorted quadrilateral with independent top-node displacements.

## SSPquadUP channel serialization loses stabilization and side pressures

- **Source:** `element/UWelements/SSPquadUP.cpp:238,244–247,794–809,862–877`.
- **Effect:** `sendSelf()` omits the pressure stabilization coefficient. `recvSelf()` reads pressures into `P` while assembly reads the separate side-pressure fields. A newly created receiver retains zero for both inputs.
- **Strut:** retains these inputs from its case file. There is no OpenSees channel serialization path.
- **Tests:** the serial cyclic fixture exercises both inputs without channel serialization.

## SSPquadUP uses the current stiffness for all Rayleigh stiffness terms

- **Source:** `element/UWelements/SSPquadUP.cpp:423–444`.
- **Effect:** both the initial and committed stiffness damping coefficients multiply the current solid tangent, even after the material response becomes nonlinear.
- **Strut:** the initial stiffness query uses the current element tangent. The global transient Rayleigh assembly corrects both stored stiffness contributions to use the current solid tangent for this element.
- **Tests:** `strut_parity_geo_sspquadup_cyclic` applies both stiffness coefficients while the PIMY tangent changes.

## brickUP maps zPerm to the Y permeability

- **Source:** `element/UP-ucsd/BrickUP.cpp:1694–1757`.
- **Effect:** both `zPerm` and `yPerm` register parameter ID 102, which updates Y alone. The legacy `hPerm` and `vPerm` names update X alone and Y plus Z, respectively.
- **Strut:** reproduced. Stage JSON stores the affected axis, so a converted `zPerm` update appears as `axis: "y"`.
- **Tests:** `strut_parity_geo_brickup_drucker_prager_cyclic` and `strut_parity_geo_brickup_lumped_cyclic` update `zPerm` with unequal initial permeabilities and lateral pore flow.
- **Builder test** `test_brickup_permeability_parameter_axes`.

## brickUP and bbarBrickUP do not serialize the lumped-mass setting

- **Source:** `element/UP-ucsd/BrickUP.cpp:140–150,1267–1282,1355–1369` and `element/UP-ucsd/BBarBrickUP.cpp:151–160,1283–1299,1375–1388`.
- **Effect:** `sendSelf()` omits `massType`, and the receiver's default constructor leaves the field uninitialized.
- **Strut:** retains `lumped_mass` from the case input. There is no OpenSees channel serialization path.
- **Tests:** the cyclic fixtures cover both mass formulations in the serial executable.

## bbarQuadUP indexes ElasticIsotropic plane-strain responses as four-component arrays

- **Source:** `element/UP-ucsd/BBarFourNodeQuadUP.cpp:152–166,408–438,478–504,722–738`. The constructor asks the material for full stress and tangent output via parameter 20. The multi-yield materials implement that request, while ElasticIsotropic keeps its 3-vector and 3-by-3 matrix.
- **Effect:** the element applies the reported elastic shear stress to the out-of-plane normal row of B. It reads past the elastic stress and tangent dimensions when forming the shear terms. In the pinned elastic probe, the out-of-bounds terms were numerically zero, while the in-range, column-major tangent alias was significant. A direct stiffness query matched the explicitly padded tangent to 1.5e-11, and resisting-force queries matched the padded stress calculation to 1.1e-11.
- **Strut:** reproduces the observed pinned response by applying the in-range aliases and using zero for the out-of-bounds terms.
- **Tests:** `strut_parity_geo_bbarquadup_elastic_cyclic` exercises the elastic behavior. `strut_parity_geo_bbarquadup_pimy_cyclic` uses the full multi-yield response.

## bbarQuadUP changes the response width of other elements sharing a soil material

- **Source:** `element/UP-ucsd/BBarFourNodeQuadUP.cpp:152–166` and `material/nD/soil/PressureIndependMultiYield.cpp:674–676`. The same parameter 20 handling is in `PressureDependMultiYield.cpp:951–952` and `PressureDependMultiYield02.cpp:1053–1054`.
- **Effect:** the mode enabling full trial stress and tangent output is stored per material definition and shared among its copies. A mixed model that reuses the same material tag for another element can change that other element's interpretation of its material output.
- **Strut:** matches the full output inside bbarQuadUP and preserves the normal output for other element types.
- **Tests:** the PIMY cyclic specimen has a single bbarQuadUP and exercises the full response.

## The 20_8_BrickUP factory prints an unrelated usage string

- **Source:** `element/UP-ucsd/Twenty_Eight_Node_BrickUP.cpp:98–143`.
- **Effect:** the insufficient-argument message lists quadrilateral arguments such as thickness, formulation, and pressure. The command actually takes 20 node IDs, a material, the fluid bulk modulus and density, three permeabilities, and up to three body accelerations.
- **Strut:** accepts the implemented positional order and reports that order for incomplete input.
- **Tests:** `strut_parity_geo_brick20up_pimy_cyclic` uses the pinned command's positional order.

## LysmerTriangle transposes the interpolation dimensions passed to its matrix product

- **Source:** `element/absorbentBoundaries/LysmerTriangle.cpp:49,223–229,363,406` and `matrix/Matrix.cpp:937–993`.
- **Effect:** the release build interprets the 9-by-3 buffer as 3-by-9. Each 3-by-3 nodal block has a single repeated stiffness or damping coefficient, rather than the physical directional submatrix. The debug dimension check rejects the product.
- **Strut:** reproduces the pinned release coefficients with explicit indices.
- **Tests:** `strut_parity_geo_lysmertriangle_drucker_prager_cyclic` includes a horizontal surface and confirms the direction and magnitude of the stored reaction.

## LysmerTriangle leaves the current spring and velocity forces out of the residual

- **Source:** `element/absorbentBoundaries/LysmerTriangle.cpp:443–513`.
- **Effect:** stages 1 and 2 calculate the spring force without adding it to the residual. The dashpot residual multiplies nodal velocities by zero. Stage 3 subtracts the stored spring reaction on each call to `getResistingForce()`, including calls made by a force recorder.
- **Strut:** reproduces the implicit transient tangent and residual behavior. The force recorder repeats the subtraction in stage 3.
- **Tests:** `strut_parity_geo_lysmertriangle_drucker_prager_cyclic` switches from stage 2 to 3 under cyclic loading and records the boundary force.

## The pinned Tcl interpreter accepts LysmerVelocityLoader without applying a load

- **Source:** `element/absorbentBoundaries/LysmerTriangle.cpp:421–430` and `domain/load/LysmerVelocityLoader.cpp:48–56` implement the load, but the Tcl element-load dispatcher does not register it.
- **Effect:** the pinned command returns successfully while leaving the element's ground velocity zero. An otherwise unloaded transient probe with this command recorded zero motion.
- **Strut:** accepts the spelling in direct Tcl and reproduces the no-op.
- **Tests:** `strut_parity_geo_lysmertriangle_drucker_prager_cyclic` supplies the command alongside explicit nodal loading.
- **Builder test** `test_lysmer_triangle_defaults_and_velocity_load_noop`.

## ASD absorbing boundaries select one stiffness Rayleigh coefficient for the free field

- **Source:** `element/absorbentBoundaries/ASDAbsorbingBoundary2D.cpp:1402–1434` and `element/absorbentBoundaries/ASDAbsorbingBoundary3D.cpp:2315–2347`.
- **Effect:** a vertical boundary uses the first nonzero coefficient in the order current, initial, and committed stiffness for its free-field column. It ignores the remaining stiffness coefficients and excludes the force-transfer and penalty stiffness from Rayleigh damping.
- **Strut:** assembles the same free-field damping and omits generic Rayleigh contributions from the boundary stiffness.
- **Tests:** `strut_parity_geo_asd_boundary_2d_free_field_cyclic` sets all three stiffness Rayleigh coefficients on a model with a side boundary.

## ASDAbsorbingBoundary3D accumulates its equivalent-brick centroid across elements

- **Source:** `element/absorbentBoundaries/ASDAbsorbingBoundary3D.cpp:429–455`.
- **Effect:** the distortion helper accumulates coordinates into a reused static vector without clearing it and divides by three rather than eight. This adds a common translation to the equivalent brick. Its size and ordering depend only on coordinate differences, aside from roundoff.
- **Strut:** forms the equivalent brick in centered coordinates and uses the same volume and Cartesian projection. It avoids history-dependent rounding of the common translation.
- **Tests:** `strut_parity_geo_asd_boundary_3d_drucker_prager_cyclic` constructs a bottom, a side, and a bottom edge successively.

## ASDAbsorbingBoundary3D retains the first force-transfer buffer width

- **Source:** `element/absorbentBoundaries/ASDAbsorbingBoundary3D.cpp:2273`.
- **Effect:** the residual builds the free-field strain operator in a static matrix sized using the first element's total nodal DOFs. It does not resize it for subsequent elements with different total widths.
- **Strut:** scatters only the three participating translations per node into each element's own operator and keeps the width independent of other elements.
- **Tests:** `strut_parity_geo_asd_boundary_3d_drucker_prager_cyclic` uses three translation DOFs per node and exercises the free-field residual.

## PML2D and PML2D_12 access eight node pointers when setting up a force recorder

- **Source:** `element/PML/PML2D.cpp:496–522` and `element/PML/PML2D_12.cpp:541–567`.
- **Effect:** their recorder callbacks read beyond arrays of four and five nodes. The pinned executable segfaulted as soon as the boundary force recorder was installed in these fixtures.
- **Strut:** computes the local force from the actual element DOFs. Strict Tcl parity records nodal displacement, auxiliary stress DOFs, and adjacent soil stress.
- **Tests:** `strut_parity_geo_pml2d_pimy_cyclic`, `strut_parity_geo_pml2d_12_pimy_cyclic`, and `tests/mojo/pml_matrices.mojo`.

## The 2D Fortran PML replaces the computed pressure-wave speed

- **Source:** `element/PML/pml_2d.f:886–887`.
- **Effect:** the stretching coefficient uses a pressure-wave speed of 750 regardless of material. Regular-domain points zero both stretches at the end of the routine.
- **Strut:** uses the reference constant and regular-domain exception.
- **Tests:** all Fortran-based 2D PML fixtures and `tests/mojo/pml_matrices.mojo`.

## PML2D_5 uses a linear mass profile alongside quadratic stiffness and damping profiles

- **Source:** `element/PML/PML2D_5.cpp:945–1110`.
- **Effect:** the mass terms use first powers of the normalized coordinates, whereas the other two matrices and all three PML2D_3 matrices use quadratic profiles.
- **Strut:** reproduces the distinct mass profile and the two linear stress modes.
- **Tests:** `strut_parity_geo_pml2d_5_pimy_cyclic`. The separately compiled reference matrix probe agreed with the quadrature formulas for all entries at the sampled geometry.

## PML2DVISCOUS computes an effective tangent and then returns the bare stiffness

- **Source:** `element/PML/PML2DVISCOUS.cpp:272–285`.
- **Effect:** the transient residual contains the integrated displacement force. The returned tangent omits its derivative.
- **Strut:** includes the integrated force and uses the bare tangent.
- **Tests:** `strut_parity_geo_pml2d_viscous_pimy_cyclic` has nonzero Rayleigh mass coefficient and corner stretching, so the integral contributes.

## The pinned 3D PML Tcl command selects the viscous factory

- **Source:** `element/TclElementCommands.cpp:586–613`, `element/PML/PML3D.cpp:194–205`, and `element/PML/pml_3d.f:119–134`.
- **Effect:** `PML` and `PMLVISCOUS` call the same 3D factory. The explicit `PML3D` and `PML3DVISCOUS` spellings are absent from the pinned Tcl registry. The unused legacy `OPS_PML3D` passes twelve properties to code that reads sixteen, and overwrites two of the supplied properties before the call.
- **Strut:** maps both native names to the pinned viscous formulation and emits the Tcl command `PML`.
- **Tests:** the pinned command probe and `strut_parity_geo_pml3d_drucker_prager_cyclic`.
- **Builder test** `test_pml_3d_alias_and_zero_center_box`.

## The 3D viscous PML has inconsistent geometry and history calculations

- **Source:** `element/PML/PML3DVISCOUS.cpp:306–327,440,515–522,914–919,940–946,1094–1107` and `element/PML/pml_3d.f:105–110,137–141`.
- **Effect:** Box classification uses a zero element center. The second-integral trial coefficient truncates to an integer, while the tangent uses the original coefficient. Commit stores the first displacement integral and leaves the committed second integral zero. The Fortran routine initializes a 27-point quadrature rule and reads additional unwritten slots when the exponent is at least three.
- **Strut:** uses the zero center for Box, reproduces the truncated history coefficient and the missing second-integral commit, and uses the 27 initialized points.
- **Tests:** `strut_parity_geo_pml3d_drucker_prager_cyclic` uses all three stretch directions at exponent two and activates both integral terms.
- **Builder test** `test_pml_3d_alias_and_zero_center_box` checks the zero-center Box classification.

## The sand CPT springs omit their discretized curves from channel serialization

- **Source:** `material/uniaxial/QbSandCPT.cpp:100,240–302` and `material/uniaxial/TzSandCPT.cpp:107,275–347`.
- **Effect:** Both materials use class tag zero and transfer only selected inputs and committed scalars. Their receivers leave the interpolation tables empty, and TzSandCPT omits the friction angle.
- **Strut:** Builds the interpolation points when loading the material definition and shares them across its instances.
- **Tests:** `strut_parity_material_qb_sand_cpt` and `strut_parity_material_tz_sand_cpt` use local construction and exercise both loading directions.

## zeroLengthContact2D resets sliding shear at commit

- **Source:** `element/zeroLength/ZeroLengthContact2D.cpp:292–313,955–1016`.
- **Effect:** Sliding commits the total tangential displacement as the stick point. An immediate force query then calculates zero shear at that same displacement.
- **Strut:** Commits the same stick point and reevaluates the force recorder against it.
- **Tests:** `strut_parity_elem_zero_length_contact_2d` records the repeating stick-slip force history and reversals under constant normal compression.

## zeroLengthContact3D uses a cross term in its second sliding tangent

- **Source:** `element/zeroLength/ZeroLengthContact3D.cpp:1093–1107`. The second tangential diagonal term uses `1 - Pt1*Pt2`.
- **Effect:** The matrix used by Newton differs from the derivative of the second sliding shear component.
- **Strut:** Uses the source coefficient in plane and cylindrical contact.
- **Tests:** `strut_parity_elem_zero_length_contact_3d_plane` and `strut_parity_elem_zero_length_contact_3d_radial` both drive two shear components through sliding.

## zeroLengthContact3D opens the Y-normal plane at zero gap

- **Source:** `element/zeroLength/ZeroLengthContact3D.cpp:750–769`.
- **Effect:** The Y-normal plane requires strictly positive overlap. The X- and Z-normal planes and the cylindrical surface include zero gap in contact.
- **Strut:** Uses the same direction-specific inequalities.
- **Tests:** The 3D plane and radial cyclic fixtures start at zero gap. The fixture for the plane uses the Z-normal direction.

## zeroLengthContactNTS2D commits slip according to the last tested pair

- **Source:** `element/zeroLength/ZeroLengthContactNTS2D.cpp:320–327,614–625,684–699`.
- **Effect:** Each pair replaces the element contact flag. Commit copies the entire shear-gap vector only if the last tested pair is sliding. The pair loop also clears the reported pressure vector before each search.
- **Strut:** Reproduces the last-pair rule for the committed shear history.
- **Tests:** `strut_parity_elem_zero_length_contact_nts2d_short` has one segment, so sliding is committed. `strut_parity_elem_zero_length_contact_nts2d_long` slides against an interior segment, so the final inactive pair prevents that update. Both compare the assembled global force.

## zeroLengthInterface2D commits all shear gaps according to the last pair

- **Source:** `element/zeroLength/ZeroLengthInterface2D.cpp:216–223,580–668`.
- **Effect:** Every pair replaces the element contact flag. The commit updates every stored shear gap when the final pair is sliding. Each trial pair also clears its candidate node's pressure, so an inactive final segment can erase that node's previous pressure.
- **Strut:** Uses the last pair to decide whether to store the shear gaps. The pressure recorder follows the per-node clearing rule. The related NTS element clears the full pressure vector.
- **Tests:** `strut_parity_elem_zero_length_interface_2d_mixed` tests a sliding point against one segment. `strut_parity_elem_zero_length_interface_2d_two_sided` checks force, pressure, gap, and tangent while both groups participate in the search.

## zeroLengthContactASDimplex reads three orientation components in 2D

- **Source:** `element/zeroLength/ZeroLengthContactASDimplex.cpp:140–149`.
- **Effect:** The 2D option checks for at least two remaining arguments, then requests three floating-point values. The pinned executable rejects a two-component orientation.
- **Strut:** Requires a three-component vector for explicit orientation in both dimensions.
- **Tests:** The implicit and IMPL-EX cyclic fixtures use the accepted three-component planar input.
- **Builder test** `test_contact_3d_origins_and_planar_implex_orientation`.

## zeroLengthContactASDimplex returns a padded planar IMPL-EX force

- **Source:** `element/zeroLength/ZeroLengthContactASDimplex.cpp:690–698,817–824`.
- **Effect:** Both planar IMPL-EX force spellings allocate a three-entry response and fill the first two entries. The recorder retains the extra zero. The query returns the two-entry vector from `getResponse`. The dimension-sized static vectors survive model wipes, so querying 2D and then 3D in one process can corrupt the heap.
- **Strut:** Preserves both response widths and sizes each element's vectors independently.
- **Tests:** `strut_parity_elem_zero_length_contact_asdimplex_implex` compares the padded predictor and the corrected local force. The two OpenSeesPy ASD contact response fixtures run in separate processes and check both widths.

## zeroLengthContactASDimplex uses unit-step extrapolation in IMPL-EX

- **Source:** `element/zeroLength/ZeroLengthContactASDimplex.cpp:989–996,1008–1018,1026–1027`.
- **Effect:** The calculated time-step ratio is overwritten with one. The last compressive residual shear strength is retained when opening unless the near-zero-gap implicit fallback applies.
- **Strut:** Extrapolates with a unit ratio and keeps the same residual-strength history.
- **Tests:** The cyclic IMPL-EX and implicit fixtures drive plastic shear during reversals. The mixed-DOF case cycles through a geometric gap.

## PileToe3D assembles stiffness in global axes and omits Rayleigh resisting force

- **Source:** `element/UWelements/PileToe3D.cpp:218–260,305–331,357–373` and `element/Element.cpp:211–233`.
- **Effect:** Although the beam nodes initialize a coordinate transformation, the toe spring acts in global `Uz`, `Rx`, and `Ry`. The inherited damping matrix contributes to the effective tangent while the overridden resisting force omits Rayleigh damping.
- **Strut:** Uses the same global directions and includes stiffness-proportional Rayleigh in the effective tangent only.
- **Tests:** `strut_parity_elem_pile_toe_3d` uses a beam along global Y. `strut_parity_elem_pile_toe_3d_transient` checks Newmark steps with stiffness-proportional Rayleigh coefficients.

## ASDEmbeddedNodeElement ignores the global Z offset in two spatial triangle modes

- **Source:** `element/CEqElement/ASDEmbeddedNodeElement.cpp:1007–1015,1197–1205`.
- **Effect:** The displacement-only and pressure-coupled triangle paths zero the third column of the inverse Jacobian. This removes the global Z offset from retained-node interpolation even for a tilted plane.
- **Strut:** Preserves that projection in those modes and uses the local-plane transformation from the separate rotational path.
- **Tests:** `strut_parity_elem_asd_embedded_node_triangle_displacement` and `strut_parity_elem_asd_embedded_node_triangle_spatial_pressure` place the constrained node off the tilted retained plane and compare every retained-node force component.

## ASDEmbeddedNodeElement uses signed planar area and tetrahedral volume

- **Source:** `element/CEqElement/ASDEmbeddedNodeElement.cpp:822–851,877–913,939–975,1265–1299,1327–1366,1397–1435`.
- **Effect:** Planar triangle penalties use the square root of signed area, so a clockwise triangle produces a non-finite stiffness. Tetrahedral penalties use the real cube root of signed volume, so reversing the tetrahedron changes the sign of its stiffness.
- **Strut:** Preserves the signed scales. Spatial triangles use the positively oriented local triangle plane, as in OpenSees.
- **Tests:** The embedded-node cyclic fixtures use ordered support and compare constrained displacements and the complete retained-node force vectors.

## Commands the pinned binary rejects or crashes on

The pinned binary cannot run these command forms.

- **`TripleFrictionPendulumX`** reads `DomainTime(iCountTime - 1)` with an initial counter of zero in `SRC/element/frictionBearing/TripleFrictionPendulumX.cpp:1727`. The published Tcl example finishes the gravity steps and can abort at teardown. Starting the domain clock before constructing the bearing gave a clean 405-step run. Strut starts its time history explicitly. The factory at lines 96–116 also copies materials starting at the plate-model argument, ignoring the last published material tag. Strut follows this mapping in `strut_parity_elem_triple_friction_pendulum_x`.
- **`elastomericBearingUFRP` (2D)** reads only one of the eleven required doubles in `element/elastomericBearing/ElastomericBearingUFRP2d.cpp:77–99`, then expects `-P` where the documented syntax supplies `a1`. Tcl rejects the documented form. OpenSeesPy can create an object when given only `uy` and enough filler tokens to pass the argument count check, but the remaining ten coefficients are uninitialized. Five fresh processes using that form all failed a static shear analysis with non-finite displacement corrections. Strut omits the factory and has no element parity case.
- **`MinUnbalDispNorm dlambda1 -det`:** without the full positional adaptive arguments, this can segfault. The converter requires the full form before `-det`.
- **`ArcLength`/`ArcLength1`:** the Tcl parser accepts only `s alpha` and rejects the determinant and adaptive options.
- **`DistributedDisplacementControl`, `ParallelDisplacementControl`, `LoadPath`:** rejected by the single-process executable.
- **`ASDShellT3 -damp` with a SecStif factor time series:** the pinned binary recorded all 104 steps and segfaulted during teardown. `damping/SecStifDamping.cpp:69–75,161–167` passes the time-series pointer to every copy and deletes it in the destructor. Strut evaluates the factor by its time-series index. The standalone section test covers this option.
- `patch circ` requires start and end angles in the pinned Tcl reader. See `material/section/TclModelBuilderSectionCommand.cpp:998–1005`. Strut accepts the short syntax as a full circle. `strut_parity_section_fiber_circular_sector` supplies `0 360` for its full ring.
- **`TensionOnly`:** registered only for Python. The Tcl interpreter rejects it, so Strut tests it against hand-derived strain histories.
- **`Joint2D` with the Penalty handler:** both fixed-center cyclic Joint2D models crashed in the pinned binary. The parity cases use Transformation.
- **`beamIntegration Chebyshev` and `beamIntegration Simpson`:** the pinned Tcl dispatcher rejects these rule names. The newer interpreter API registers both.

## Commands that were never available in released OpenSees

Strut does not accept these commands.

- `PlateBearingConnectionThermal` has a disabled Tcl factory in `SRC/material/uniaxial/TclModelBuilderUniaxialMaterialCommand.cpp:820–827` and `SRC/runtime/commands/modeling/uniaxialMaterial.cpp:248–255`. Pinned OpenSees 3.8.0 Tcl returns an error and OpenSeesPy 3.8.0 reports an unknown material.
- `RambergOsgoodSteel` (also `RambergOsgood`) was withdrawn in May 2024 because it gave unreliable results. The factory returns null in `SRC/material/uniaxial/RambergOsgoodSteel.cpp:51–63`.
- `fTruss` is a FEAP interface demo gated by `OPSDEF_ELEMENT_FEAP` in `SRC/element/TclElementCommands.cpp:1824–1832`.
- `PlaneStressUserMaterial` needs the restricted PSUMAT source. Public builds use the stub in `SRC/material/nD/PlaneStressUserMaterial.cpp:38–58`. The pinned OpenSeesPy 3.8.0.0 wheel accepts the material and `PlateFromPlaneStress` calls from `doc_rcshearwall`, but both print `PSUMAT - NOT DEFINED IN THIS VERSION, SOURCE CODE RESTRICTED`. Strut excludes this restricted material.
- `Brick8N` is a legacy UC Davis element with no Tcl registration. See `SRC/doc/BrickCommands.tex:7`.
- `Brick27N` is a legacy UC Davis element with no Tcl registration. See `EXAMPLES/ExampleScripts/PureShearTest_27NodeElement.ops:80`.
- `ElasticCrossAnisotropic` is a legacy UC Davis material with no Tcl registration. See `SRC/material/nD/ElasticCrossAnisotropic.cpp`.

OpenSees master added Tcl support for TensionOnly, Chebyshev, Simpson, and Penalty on 2026-11-28 (`f85dec89`). Those changes are still unreleased. Upstream restored BarSlip's `ancLratio` on 2026-06-01 (`d8ebe567`) after 3.8.0. Strut matches 3.8.0.

## Adding an entry

When parity work turns up OpenSees behavior that looks wrong, match it in Strut anyway unless it crashes or cannot be matched. Then add an entry here with the source location, the effect, what Strut does, and the affected cases. Keep the full measurements in the case's `disabled_reason` and refer to the case from here.

## Rigid diaphragm runtime checks the retained node twice

- **Source** `runtime/commands/domain/rigid_links.cpp:301–307`.
- **Effect** The loop checks the retained node's dimensions and DOF count where it says it checks the constrained node. A constrained node with shorter coordinates can reach the three-coordinate read.
- **Strut** Both batch front ends use zero for an absent coordinate when constructing the typed diaphragm matrix, following the Python converter.
- **Cases** `test_spatial_rigid_constraints` uses three-coordinate, six-DOF diaphragm nodes. No enabled off-dimension diaphragm parity case was identified.

## Rigid link lookup can dereference a missing constrained node

- **Source** `runtime/commands/domain/rigid_links.cpp:55–64` and `:166–175`.
- **Effect** The check after the constrained-node lookup tests the retained pointer again, so a missing constrained node can reach the coordinate read.
- **Strut** The native command reports the missing node as a script error. The Python converter does not register `rigidLink`.
- **Cases** No enabled direct-Tcl case invokes `rigidLink`.

## ElasticPP can retain a rejected trial's tangent after revert

- **Source** `material/uniaxial/ElasticPPMaterial.cpp:232–239`.
- **Effect** Revert restores the committed strain and stress. The tangent can still reflect a rejected elastic or plastic trial.
- **Strut** Both scalar fiber layouts retain the trial tangent and restore the other response fields.
- **Cases** `strut_parity_uniaxial_elasticpp_asym` and the 2D and 3D ElasticPP fiber triage frames use this material.

## Hardening can commit plastic history from a rejected trial

- **Source** `material/uniaxial/HardeningMaterial.cpp:117–161,186–201`.
- **Effect** An elastic trial leaves the previous trial's plastic strain and hardening intact. Revert leaves them intact as well. A later elastic commit can therefore store plastic history from an earlier rejected trial.
- **Strut** The scalar and SIMD updates keep the previous trial plastic values on elastic steps. The 2D compact fiber path also keeps the previous trial response and plastic history on revert.
- **Cases** `strut_parity_uniaxial_hardening` and the 2D Hardening fiber triage frame use this material. The [two-bar verification](solver-council.md) shows the effect on the force after unloading and reloading.

## Concrete02 can retain response from an earlier trial near committed strain

- **Source** `material/uniaxial/Concrete02.cpp:168–185,293–304`.
- **Effect** A strain within machine epsilon of the committed strain resets compression and tension history and updates strain. Stress and tangent can still come from an earlier trial.
- **Strut** The scalar and banked kernels preserve the prior response on that branch. The compact MinMax path retains the underlying Concrete02 response while the wrapper reports failure.
- **Cases** `strut_parity_uniaxial_concrete02_tension`, the Concrete02 fiber-history tests, and the MinMax(Concrete02) fiber triage frames cover the affected paths.

## Concrete02 accepts zero tensile strength and zero softening modulus

- **Source** `SRC/material/uniaxial/Concrete02.cpp:422–453`.
- **Effect** With `ft = Ets = 0` the computed tensile cutoff is NaN. The
  comparison with that cutoff falls through to zero stress and a residual
  tangent of `1.0e-10` for positive tensile strain. At zero strain it retains
  the initial elastic tangent.
- **Strut** Accepts the zero parameter pair and uses the same comparison order
  in scalar and vectorized fiber evaluations.
- **Case** The published `ExampleScripts/Test-BoucWenInfill.tcl` uses this
  parameter pair for both concrete materials. The fiber trial tests check the
  two tensile envelope branches.

## MinMax can keep a rejected trial's failure response after revert

- **Source** `material/uniaxial/MinMaxMaterial.cpp:140–151,172–234`.
- **Effect** Revert resets the wrapped material when failure has not been committed. The wrapper can still report zero stress and the failed tangent until the next accepted trial because revert leaves the trial failure flag set.
- **Strut** Both scalar fiber layouts update the wrapped state on a successful revert and keep masking its response while the trial failure flag is set.
- **Cases** `strut_parity_uniaxial_minmax` covers the wrapper. The compact MinMax case in `tests/mojo/test_fiber_trial.mojo` checks rejected and committed failures against the generic layout.

## Hysteretic can retain response from an earlier trial

- **Source** `material/uniaxial/HystereticMaterial.cpp:206–225,451–477`.
- **Effect** A trial within epsilon of the committed strain can leave stress,
  tangent and loading direction from the preceding trial. Revert restores the
  committed strain and stress and leaves the trial tangent at its previous value.
- **Strut** The generic and flat fiber paths share the early returns. The flat
  banks preserve the trial tangent on revert.
- **Cases** `strut_parity_uniaxial_hysteretic`, `hysteretic_cycle` and
  `tests/mojo/test_fiber_trial.mojo`.

## Steel4 can merge parent curves during a discarded trial

- **Source** `material/uniaxial/Steel4.cpp:502–517,554–611,699–722`.
- **Effect** A trial can change the parent cursor and reversal origins. Revert
  restores the committed step and leaves the cursor and origins at their current
  values. On a merged curve, the finite-difference tangent probe also saves
  properties at the perturbed strain.
- **Strut** Both paths keep the parent store and its cursor outside the banks and
  use the same merged-curve stress and tangent calculation.
- **Cases** `strut_parity_material_steel4` and `tests/mojo/test_fiber_trial.mojo`.

## HystereticSM's negative XY alias uses the global coordinate order

- **Source** `material/uniaxial/HystereticSMMaterial.cpp:144–172` and `:272–275`.
- **Effect** `-negEnvXY` appends negative envelope pairs without setting the global XY ordering flag. Used alone, it reads force first and deformation second, the same order as `-negEnv`.
- **Strut** Both Tcl front ends preserve the global ordering behavior. An explicit XY order flag or a positive XY envelope flag switches both envelopes to deformation first.
- **Cases** `test_hysteretic_sm_negative_xy_alias` in `tests/mojo/test_opensees_builder.mojo` exercises `-negEnvXY` with and without global XY ordering. No enabled recorder parity case using the alias was identified.

## Planar singleFPBearing skips the shear distance option

- **Source** `element/frictionBearing/SingleFPSimple2d.cpp:123,131–155`.
- **Effect** The factory compares the option pointer to the `"-shearDist"` literal by address. The parsed option does not match and the bearing keeps its default shear distance of zero.
- **Strut** Both Tcl front ends reject the planar option. Omitting it preserves the OpenSees default.
- **Cases** `strut_parity_elem_single_fp_2d` uses the default.
- **Builder test** `test_planar_single_fp_bearing_defaults_to_zero_shear_distance` checks the default shared by both front ends.

## The legacy spatial forceBeamColumnCBDI selects the regular force element

- **Source** `element/forceBeamColumn/TclForceBeamColumnCommand.cpp:497–528,1507–1526`.
- **Effect** Both legacy Tcl parsing paths select CBDI in two dimensions and use the regular force beam-column for the same spelling in three dimensions.
- **Strut** Both Tcl front ends apply CBDI settings in two dimensions and lower the spatial spelling to `forceBeamColumn3d`.
- **Cases** `strut_parity_elem_force_beam_cbdi` exercises the planar branch.
- **Builder test** `test_force_beam_cbdi_dimension_selects_formulation`.

## FullGenEigenSolver returns the smallest modes with `-findLargest`

- **Source** `system_of_eqn/eigenSOE/FullGenEigenSolver.cpp:83,252–258,370–390`.
- **Effect** The solver accepts `findSmallest` but always sorts eigenvalues in ascending order and selects from the beginning of that order.
- **Strut** The batch Tcl front ends ignore `-findLargest` when a FullGenLapack alias selects this solver.
- **Cases** `opensees_source_verification_small_eigen` exercises `-findLargest`. `strut_parity_analysis_modal_damping_single_ratio` uses FullGenLapack with its default ordering.

## Legacy modalDamping can index past the available modes

- **Source** `tcl/commands.cpp:8748–8759,8774–8783`.
- **Effect** The command warns that it ignores excess factors but its assignment loop uses the argument count to index a vector sized to the mode count.
- **Strut** Both batch Tcl front ends truncate excess factors to the available mode count.
- **Cases** `strut_parity_analysis_modal_eigen_3d` supplies one factor for each of its 18 modes. No enabled recorder parity case using excess factors was identified.

## SecantNewton ignores the bare `-initial` flag

- **Source** `tcl/commands.cpp:3998–4039`.
- **Effect** The option loop accepts `-initial` by skipping it. Both tangents keep their current settings unless changed through `-iterate` or `-increment`.
- **Strut** Both batch Tcl front ends preserve the tangent settings when they encounter the bare flag.
- **Cases** `strut_parity_analysis_secant_newton_static` and `strut_parity_analysis_secant_newton_transient` exercise the bare flag.
- **Builder test** `test_secant_newton_ignores_bare_initial_flag`.

## A BeamContact2D friction update applies to all ContactMaterial2D instances

- **Source** `material/nD/UWmaterials/ContactMaterial2D.cpp:48,408–425,497`.
- **Effect** Updating the friction flag on a selected element changes a static material flag. Other instances observe the same switch.
- **Strut** Both batch Tcl front ends stage one domain-wide flag when the element selection intersects BeamContact2D.
- **Cases** `strut_parity_geo_beam_contact2d_slide` and `strut_parity_geo_beam_contact2d_slide_displacement` exercise the staged update.
- **Builder test** `test_beam_contact_friction_update_is_domain_wide`.

## LoadControl ignores an incomplete adaptive argument list

- **Source** `analysis/integrator/LoadControl.cpp:58–87`.
- **Effect** The factory reads the iteration count and increment bounds only when all three arguments follow the initial increment. One or two trailing arguments leave the defaults in effect.
- **Strut** Both batch Tcl front ends preserve the fixed increment for an incomplete list of positional adaptive arguments.
- **Cases** `opensees_source_example_8_1` exercises the partial form.
- **Builder test** `test_load_control_ignores_incomplete_adaptive_group`.

## SteelMP retains the previous trial response at the committed strain

- **Source:** `material/uniaxial/SteelMP.cpp:132–157` and `:159–188`.
- **Effect:** When the strain increment is at most machine epsilon, the trial call restores committed history but leaves stress and tangent from the previous trial. The Tcl factory at lines 68–78 also ignores one or two trailing optional arguments before switching to a five-number read.
- **Strut:** reproduces both behaviors.
- **Tests:** `strut_parity_material_steel_mp` covers the cyclic constitutive path.
- **Builder test** `test_steel_mp_optional_arguments` checks the factory's optional argument counts.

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
- **Builder test** `test_bar_slip_overwrites_strength_damage_limit`.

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

- **J2Plasticity plastic multiplier perturbation.** In
  `SRC/material/nD/J2Plasticity.cpp`, `J2Plasticity::plastic_integrator`
  reduces the converged plastic multiplier by a factor of `1 - 1e-8`.
  This leaves the updated stress slightly off the converged yield surface.
  Strut applies the same factor before updating plastic strain, hardening
  and the tangent. Affected parity cases are `strut_parity_geo_j2_plasticity_brick`
  `strut_parity_geo_j2_plasticity_sspquad`, and `strut_parity_geo_j2_plasticity_shell`.

- **J2PlaneStress initial tangent and thickness iteration.** In
  `SRC/material/nD/J2PlaneStress.cpp`, `getInitialTangent` selects the
  in-plane entries of the 3D tangent without condensation. SSPquad uses these
  entries for stabilization. In `setTrialStrain`, the final update of the
  thickness strain occurs after the final stress evaluation. Strut uses the
  same initial entries and retains the updated thickness strain as the
  starting value for the next trial. Affected parity case is
  `strut_parity_geo_j2_plasticity_sspquad`.

- **Plate-fiber thickness iteration.** In
  `SRC/material/nD/J2PlateFiber.cpp`, `PlateFiberMaterial.cpp`, and
  `PlaneStressMaterial.cpp`, each `setTrialStrain` advances the stored
  out-of-plane strain after evaluating stress, even on the final iteration.
  Strut keeps stress and history from that evaluation and starts the next
  trial from the advanced thickness strain. In the plane-stress J2 wrapper
  the other condensed strains stay zero for membrane loading. Affected
  parity case is `strut_parity_geo_j2_plasticity_shell`.

- **Rounded Lobatto thickness rule in PlateFiber.** In
  `SRC/material/section/MembranePlateFiberSection.cpp`, `sgLobatto` and
  `wgLobatto` use truncated decimal constants for the interior points and
  their weights. This shifts the thickness moments and the strain at each
  interior fiber slightly. Strut uses those literals for the integrated
  J2 and orthotropic PlateFiber sections. Affected parity cases are
  `strut_parity_geo_j2_plasticity_plate_fiber` and
  `strut_parity_geo_j2_plasticity_viscous_plate_fiber`.

- **NDFiber Tcl torsion argument and centroid flag.** In
  `SRC/material/section/TclModelBuilderSectionCommand.cpp`, the 3D
  fiber-section builder rejects a missing torsion argument before it
  knows whether it will construct a uniaxial or nD section. In the nD
  branch it drops that argument and derives torsion from the fibers.
  The same builder passes `currentSectionComputeCentroid` in the
  `alpha` slot of the nD constructor, so `-noCentroid` sets the
  shear factor to zero and still computes a centroid. Strut preserves
  the builder's argument semantics. The torsion behavior is covered by
  `strut_parity_geo_nd_fiber_3d_force` and
  `strut_parity_geo_nd_fiber_3d_disp`.

- **WFSection2d web-thickness subdivision overcounts area.** In
  `SRC/material/section/integration/WideFlangeSectionIntegration.cpp`,
  `getNumFibers` multiplies the web count by `Nftw`. The location and
  weight methods still use only `Nfdw` to compute the depth spacing and
  individual web area, so extra fibers extend beyond the web and repeat
  the web area. Strut matches those locations and weights before computing
  the centroid. Affected parity case is `strut_parity_geo_wf_section_2d`.

- **zeroLengthSection orientation arity differs across OpenSees builders.**
  The legacy Tcl route in `SRC/element/zeroLength/TclZeroLength.cpp` requires
  both orientation vectors in 2D. The OPS factory in
  `SRC/element/zeroLength/ZeroLengthSection.cpp` reads only the 2D x vector
  and synthesizes y. Strut's Tcl converter follows the pinned legacy
  builder and keeps both vectors. Affected case is
  `strut_parity_geo_elliptical_section`.

- **Iso2spring reports three resultants and two deformations.** In
  `SRC/material/section/Isolator2spring.cpp`, `getOrder` returns three
  and `getSectionDeformation` returns two. The third resultant is a
  moment computed from axial force and shear displacement, while its
  tangent row and column are zero. `revertToLastCommit` leaves the
  equilibrium guess in place. Strut follows the same recorder widths,
  tangent and retained equilibrium guess. Affected parity case is
  `strut_parity_geo_iso2spring_section`.

- **PlasticDamageConcrete3d splits by individual stress components.** In
  `SRC/material/nD/PlasticDamageConcrete3d.cpp`, `StrsDecA` assigns each
  Voigt component to its positive or negative part by sign, with a half
  split near zero. The damage response therefore depends on the axes in
  which the strain is applied. Strut uses the component split and the
  reference compression tangent's unweighted shear derivative.
  Affected cases are `strut_parity_geo_plastic_damage_concrete_brick`
  and `strut_parity_geo_plastic_damage_concrete_shell`.
- **PlasticDamageConcretePlaneStress returns zero strain and uses the
  elastic small-shear tangent.** In
  `SRC/material/nD/PlasticDamageConcretePlaneStress.cpp`,
  `setTrialStrain` copies element strains to `eps[]`, while
  `getStrain()` returns a separate vector that the update leaves at
  zero. The same update forces the elastic shear derivative when the
  trial shear stress magnitude is below 1e-13. Strut preserves those
  behaviors in the recorder and constitutive update. Affected cases
  are `strut_parity_geo_plastic_damage_concrete_plane_stress` and
  `strut_parity_geo_plastic_damage_concrete_shell`.

- **ASDConcrete3D halves unresolved shear in both spectral projectors.**
  In `SRC/material/nD/ASDConcrete3DMaterial.cpp`,
  `StressDecomposition::compute` assigns half of the complement of the
  principal-axis projectors to tension and half to compression. The
  complement influences the nominal tangent even if all principal
  stresses have the same sign. Strut uses the same partition and
  1e-8 absolute off-diagonal cutoff in `Eigen3`. Affected cases are
  `strut_parity_geo_asd_concrete_3d_brick`,
  `strut_parity_geo_asd_concrete_3d_shell`, and
  `strut_parity_geo_asd_concrete_3d_implex`.
- **Several elements discard the ASDConcrete3D IMPL-EX error status.**
  `SRC/element/brick/Brick.cpp` and `SRC/element/UWelements/SSPbrick.cpp`
  return zero from `update` after calling `setTrialStrain`.
  `SRC/element/brick/BbarBrick.cpp` likewise discards the result in its
  residual/tangent routine. `SRC/element/shell/ShellMITC4.cpp` and
  `ShellNLDKGQ.cpp` read section stresses after a section update without
  propagating the return code. Strut retains the error for recording and
  follows the wrapped material's early exit from thickness condensation.
  The affected transient case is
  `strut_parity_geo_asd_concrete_3d_implex`.

### Elastic force beam-column never commits its sections

Both `SRC/element/forceBeamColumn/ElasticForceBeamColumn2d.cpp:316` and
`ElasticForceBeamColumn3d.cpp:316` forward commit and revert to their coordinate
transformation only. The fiber sections still evaluate trial stresses for
recorders, but they keep their initial committed material history across load
reversals. Strut likewise evaluates these fibers without committing or reverting
their material state. The cyclic `elem_elastic_force_beam_column_sections_2d`
and `elem_elastic_force_beam_column_sections_3d` parity cases exercise this
through the first integration point’s recorded forces.

### Three-dimensional beam-column joint recorder side effects

`SRC/element/joint/BeamColumnJoint3d.cpp:1289–1291` allocates 12 entries for the
`externalDisplacement` response. The corresponding `getResponse` loop stores
24 external DOFs in that allocation. The pinned reference writes 12 columns
before aborting during cleanup. Strut returns the same 12 reported values
without the out-of-bounds write. The strict 3D recorder fixture omits this route.

The `deformation` case of `BeamColumnJoint3d::getResponse` assembles into a
function-static vector without clearing it. `SRC/matrix/Vector.cpp` implements
`Assemble` with addition. Each call therefore adds the current projected
external and internal displacements to everything previously recorded, even
across joints in the same model. Strut carries the accumulator across calls
in the assembly cache. `elem_beam_column_joint_recorders_3d` covers the
accumulating response through multiple cyclic reversals.

### Joint2D short-syntax damage and Kratzig history

In `SRC/element/joint/Joint2D.cpp:305`, the short syntax declares a second
panel damage pointer inside the lookup block. The pointer given to the element
remains null, so the damage recorder reports zero even though Tcl required a
registered damage tag. Strut validates the tag and leaves the spring without
a damage model for this syntax. `elem_joint2d_short_damage` verifies the zero
history. The long syntax copies the supplied damage models to their springs.

In `SRC/damage/Kratzig.cpp:68–194`, most sign branches leave some of the
positive and negative history variables uninitialized, then use them in the
damage calculation and assign them to committed history. The pinned binary
reads those variables from floating-point registers with no preceding write
on the first positive branch. Strut rejects Kratzig for Joint2D because that
response has no defined source behavior to reproduce.

`SRC/damage/HystereticEnergy.cpp:91–143` selects its excursion update with
exact comparisons against zero. Near an elastic branch, it also restores all
recoverable energy when subtraction produces a negative roundoff remainder.
Strut retains these comparisons. The hysteretic energy case crosses zero
between committed steps and yields both springs on the first step.

Builder test `test_joint2d_short_damage_is_dropped` checks short- and long-form damage assignment in the typed model.

### zeroLengthND soil material copy and stage selection

The 2D constructor in `SRC/element/zeroLength/ZeroLengthND.cpp:142,175`
requests a copy using `PlaneStrain2D`. PressureIndependMultiYield only
accepts `PlaneStrain` or `ThreeDimensional` in
`SRC/material/nD/soil/PressureIndependMultiYield.cpp:597`. The pinned
reference rejects the 2D combination during construction. Strut's
continuum point can use plane strain, but the strict soil recorder
case uses the 3D combination. The pinned reference also reports that
`updateMaterialStage` has no effect for a soil material installed only
through this element. The strict `elem_zero_length_nd_material_pimy`
case compares the default stage.

## A patterned SP can restrain another DOF on a Transformation slave

- **Source** `analysis/dof_grp/TransformationDOF_Group.cpp:1013–1030` counts the independent DOFs preceding an SP's physical DOF and writes `-1` into that position in the reduced equation list. When the SP is on an MP-dependent DOF, that position can belong to the next independent DOF.
- **Effect** Adding vertical SPs to both top nodes of the cyclic PM4Sand calibration restrains the tied node's pore-pressure DOF even after the script removes its drainage fixity. The retained top node's pressure DOF enters the solve, but the tied node's pressure stays zero.
- **Strut** Applies the same equation exclusion when a transient Transformation stage adds a patterned SP to an MP-dependent DOF.
- **Tests** `test_transformation_pattern_sp_on_slave_restrains_next_independent_dof` checks that the affected DOF becomes free once the patterned SP is removed. `doc_pm4sand_cyc_cal` exercises the vertical SP and drainage release together.

## Transformation applies a retained displacement change twice at a tied node

- **Source** `analysis/dof_grp/TransformationDOF_Group.h:44–45` enables incremental SP and MP handling. In `analysis/dof_grp/TransformationDOF_Group.cpp:480–558,1034–1093`, the load application copies the current retained SP values to the slave. Newmark's first correction then adds the change from the previous retained value to a slave component without its own SP.
- **Effect** At a cyclic calibration step that increases the retained node's horizontal displacement from zero to `5e-6`, the tied node reaches `1e-5`. The horizontal strain and stress reflect both nodal displacements.
- **Strut** Applies the retained SP value in the Newmark predictor and then adds the retained increment to the unprescribed slave component during the correction.
- **Tests** `test_transformation_adds_retained_sp_increment_after_the_slave_predictor` checks two successive increments. `doc_pm4sand_cyc_cal` records both top nodes' horizontal displacements and the resulting SSPquadUP strains and stresses.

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
- **Builder test** `test_sanisand_ms_tolerance_argument_counts`.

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

## CatenaryCable mass by integration falls back to lumped mass

`element/catenaryCable/CatenaryCable.cpp:1251–1266,1295–1299` dispatches
`massType 1` to a stub that prints a diagnostic and calls the lumped-mass
routine. Strut uses the same lumped mass based on the unstretched cable
length. The `strut_parity_elem_catenary_cable_transient_mass` case checks
the effect on displacement, reaction and resisting force during transient
nodal loading.

Builder test `test_catenary_cable_preserves_mass_request` checks that the mass
selection reaches the built element.

## Viscous material stress ignores the minimum-velocity floor

- **Source:** `material/uniaxial/ViscousMaterial.cpp`, `getStress()` computes a floor-limited magnitude, then overwrites it with `C*pow(absRate, Alpha)`. The separate damping tangent still uses the floor.
- **Effect:** the reported material force can fall below the floor-limited magnitude, including at zero velocity for a positive exponent.
- **Strut:** the supported linear Viscous material reports the signed relative velocity times its coefficient, including zero at rest.
- **Tests:** `strut_parity_pm4sand_quadup_column_shaking` records the dashpot force through consolidation and base shaking.

## Transformation support motions added after an eigen analysis

- **Source** `SRC/analysis/handler/TransformationConstraintHandler.cpp` enumerates domain and load-pattern SP constraints together. `SRC/analysis/dof_grp/TransformationDOF_Group.cpp`, in `addSP_Constraint`, stores one SP pointer per DOF. `SRC/domain/constraints/ImposedMotionSP.cpp`, in `applyConstraint`, writes nodal velocity and acceleration and leaves displacement application to the handler.
- **Effect** Ex7's multiple-support script fixes its support DOFs, initializes the transient analysis with `eigen`, and adds imposed motions to those DOFs afterward. The pinned Tcl run keeps the support displacement zero at the first transient step. Adding the motion before initializing the handler yields a nonzero prescribed support displacement instead.
- **Strut** retains the pre-motion eigen command in the staged data and emits it before the support pattern in generated Tcl. Live Tcl tracks the same initialization after switching from penalty gravity to Transformation. The solver retains the original fixed-displacement treatment for this case.
- **Cases** `opensees_example_ex7_frame3d_analyze_dynamic_eq_multiplesupport`. The original and generated Tcl histories pass the harness's parser check with the initialization order preserved.

## Uniform excitation can leave Newmark's initial velocity unchanged

- **Source** `SRC/domain/pattern/UniformExcitation.cpp`, `setDomain`, sets the committed nodal velocity. `SRC/domain/domain/Domain.cpp`, `addLoadPattern`, leaves the domain stamp unchanged for a pattern without SP constraints. `SRC/analysis/analysis/DirectIntegrationAnalysis.cpp`, `eigen` and `domainChanged`, initializes Newmark's stored velocity before the pattern is added.
- **Effect** After the transient eigen solve, `nodeVel` can report the pattern's `-vel0`, but the first Newmark step uses the velocity stored before the pattern. With either the specified `-vel0` or zero, OpenSees 3.8.0 Tcl produces the same first-step displacement in Ex8.
- **Strut** Batch Tcl and the live 3D diaphragm transition carry the pre-pattern initial velocity into the transient solve.
- **Parity** `opensees_example_ex8_genericframe3d_analyze_dynamic_sine_uniform`.

## ForceBeamColumn2d section forces can jump under roundoff-sized perturbations

- **Source:** `element/forceBeamColumn/ForceBeamColumn2d.cpp:1423–1439` and
  `:1530–1574`. The element updates the section resultants before correcting
  the basic force and can accept an update with a nonzero section force
  residual when the compatibility work is below the element tolerance.
- **Effect:** In the Ex3 cantilever, changing the gravity load by three
  binary64 ULPs in pinned OpenSees changes the free-end section moment at
  recorder row 264 from approximately 8.66e-6 to 2.20e-5. The behavior is
  pronounced for moment channels whose reference peaks are close to zero.
- **Strut:** Retains the computed section resultants at acceptance. In
  reciprocal prescribed-displacement replay, both engines follow the moment
  change when given the alternate displacement history.
- **Tests:** `opensees_example_ex3_canti2d_analyze_dynamic_eq_uniform` remains
  disabled with a worst normalized response error of 0.0335244 against the
  pinned reference.

## Transformation updates affected force beams twice at the Newmark predictor

- **Source** `SRC/analysis/model/AnalysisModel.cpp:591–610` applies constraints
  before updating the domain. `SRC/analysis/handler/TransformationConstraintHandler.cpp:460–477`
  also updates elements connected to a constrained node while applying the constraints.
  `SRC/domain/node/Node.cpp:720–747` stores the nodal displacement increment.
- **Effect** `ForceBeamColumn2d::update` runs the compatibility solve with element
  loads even when the displacement increment is zero. A prescribed support move
  passes the same nonzero increment to both updates. The second update can change
  the section trial history, tangent and first Newton residual.
- **Strut** Repeats compatibility for transformed planar force beams with active
  element loads or imposed nodal movement and for loaded linear spatial fiber
  beams. Both planar updates read the same trial increment before Newmark
  forms the residual and tangent.
- **Cases** `strut_parity_analysis_force_beam_2d_newmark_transformation` and
  `strut_parity_analysis_force_beam_3d_newmark_transformation` record section
  forces and displacements for four steps following a gravity preload.
  The Ex5 through Ex8 dynamic frame examples exercise element loads, and Python
  Examples 4b and 4c exercise imposed support movement.

## MultiYieldSurfaceClay ignores the optional factory arguments

- **Source** `material/nD/soil/MultiYieldSurfaceClay.cpp:69–127`.
- **Effect** The factory reads six values and supplies defaults for friction angle, reference pressure, pressure dependence and yield-surface count regardless of the optional argument text.
- **Strut** Native Tcl accepts omitted options and explicit defaults. Other forms fall back while the Python converter still interprets the optional values.
- **Tests** `strut_parity_geo_multi_yield_surface_clay_quad` supplies explicit defaults.
- **Builder test** `test_multi_yield_surface_clay_defaults` checks omitted and explicit default options.

## SteelMP silently ignores partial optional argument lists

- **Source** `material/uniaxial/SteelMP.cpp:38–86`.
- **Effect** Supplying one or two of the five optional values leaves all defaults in effect. Supplying three or four values reaches the five-value read and fails.
- **Strut** The native Tcl parser follows the same argument-count behavior.
- **Tests** `test_steel_mp_optional_arguments` in `tests/mojo/test_opensees_builder.mojo` covers omitted, ignored partial, and complete optional arguments. The enabled `strut_parity_material_steel_mp` case uses the complete form.
## The Tcl eigen command ignores linear-system options

- **Source** `SRC/tcl/commands.cpp:5711` warns on unrecognized eigen options
  and continues parsing.
- **Effect** `eigen -UmfPack`, `eigen -SuperLU`, and `eigen -ProfileSPD`
  keep the selected eigensolver. With no preceding solver option they use
  the default generalized ARPACK solve.
- **Strut** accepts these three options without changing the modal solve.
- **Cases** `opensees_source_verification_eigen_frame_extra` exercises the
  options alongside `-genBandArpack` and `-fullGenLapack`.

## ElasticBeam2d omits the deformation recorder aliases

`element/elasticBeamColumn/ElasticBeam2d.cpp:1504–1507` registers the spelling
`deformatons` and the aliases `basicDeformation` and `basicDeformations`. The
`deformation` and `deformations` spellings used in the wiki scripts produce
time-only recorder rows in pinned OpenSees 3.8.0.

Strut follows the registered spellings. The
`opensees_example_ex1a_canti2d_eq` and `opensees_example_ex1a_canti2d_push`
cases compare every timestamp in `Data/DCol.out` against OpenSees. The
`basicDisplacement` and `basicDisplacements` aliases also yield no columns.

## HookGap leaves the combined stress and tangent outputs unwritten

- **Source** `material/uniaxial/HookGap.cpp:133–137`, `material/section/FiberSection2d.cpp:390–394`, and `material/section/FiberSection3d.cpp:467–477`.
- **Effect** Fiber sections read automatic variables that `HookGap::setTrial` leaves unwritten. The values are undefined or come from a previous fiber.
- **Strut** Evaluates the same stress and tangent as OpenSees' `getStress` and `getTangent` accessors, which are used by trusses. It also preserves the trial strain and response on revert, as OpenSees does.
- **Tests** `strut_parity_material_hook_gap` covers the truss path. Direct HookGap fibers can differ from the reference because their section response is undefined.

## ImpactMaterial retains the previous trial response at a closed-gap hold

- **Source** `material/uniaxial/ImpactMaterial.cpp:122–157` and `:194–198`.
- **Effect** A trial strain equal to the committed strain in a closed gap leaves both trial stress and tangent unchanged. Reverting to the last commit restores strain and stress but keeps the trial tangent.
- **Strut** Preserves both behaviors.
- **Tests** `strut_parity_material_impact` exercises contact closure, unloading, and reopening.

## JankowskiImpact returns the negative of the stress derivative

- **Source** `material/uniaxial/JankowskiImpact.cpp:167–175`.
- **Effect** The closed-gap tangent has a negative sign in both approach and restitution, even though the derivative of the compressive stress with respect to strain is positive for positive stiffness, mass, and damping and an exponent above one.
- **Strut** Uses the signed tangent from the pinned implementation.
- **Tests** `strut_parity_material_jankowski_impact` exercises approach and restitution in the same transient run.

## ElasticPowerFunc uses a different tangent formula at zero strain

- **Source** `material/uniaxial/ElasticPowerFunc.cpp:173–183` and `:200–213`.
- **Effect** For exponents below one, the zero-strain tangent uses machine epsilon as the power base and omits the exponent multiplier used at every nonzero strain.
- **Strut** Preserves the same zero-strain formula for both initial stiffness and trial response.
- **Tests** `strut_parity_material_elastic_power_func` uses a fractional exponent above one. The special branch for exponents below one is outside that case.

## NineNodeMixedQuad indexes the excitation vector with the node index

- **Source** `element/fourNodeQuad/NineNodeMixedQuad.cpp:609–613`.
- **Effect** The element copies the same excitation component into both DOFs of each node and reads beyond the two-component acceleration vector from the third node onward. Uniform-excitation results can depend on the build and process state.
- **Strut** Assembles the consistent mass matrix for modal and transient analysis. The continuum uniform-excitation path does not reproduce the invalid acceleration reads.
- **Tests** `test_nine_node_mixed_quad_uses_linear_volume_projection` covers static parity. Uniform excitation is outside that comparison.

## NineNodeMixedQuad indexes recorder coordinates outside the Gauss table

- **Source** `element/fourNodeQuad/NineNodeMixedQuad.cpp:1423–1430`.
- **Effect** Recorder metadata uses the point number to index a three-entry array of one-dimensional Gauss coordinates. Points four through nine read past the array, and even the first three points can print the wrong pair of coordinates. Stress and strain samples still come from the correct material point.
- **Strut** Records the sampled material response using the corresponding two-dimensional integration point.
- **Tests** `test_nine_node_mixed_quad_uses_linear_volume_projection` compares the material values at the third point.

## NineNodeMixedQuad cannot create its all-point stress recorder

- **Source** `element/fourNodeQuad/NineNodeMixedQuad.cpp:1421–1457`.
- **Effect** The `stresses` branch sits inside the `material` and `integrPoint` branch, whose response names make the inner `stresses` condition unreachable. Pinned OpenSees leaves the recorder empty.
- **Strut** Accepts the per-point material response forms.
- **Tests** `test_nine_node_mixed_quad_uses_linear_volume_projection` records one material point.

### ElasticTube optional shape factor

- **Source:** `SRC/material/section/ElasticTubeSection3d.cpp`, `OPS_ElasticTubeSection3d`. The optional value is read into `data`, but the constructor receives an uninitialized local `shape`.
- **Effect:** With the optional argument omitted, the released Tcl binary uses the default shear factor of one. With an explicit value (tested with 0.6, 0.9 and 1.0), the same six-DOF zero-length section is singular under transverse load. The uninitialized value is compiler-dependent.
- **Strut:** Uses unit shear factor in the default form and zero shear stiffness for the explicit option, matching the observed release.
- **Case:** `strut_parity_geo_elastic_tube` exercises the default under axial, shear, torsion and biaxial bending loads.

## QzSimple2 can crash when suction is the only optional argument

- **Source** `material/uniaxial/PY/QzSimple2.cpp:63–91` is the registered factory. It declares a zero-initialized array and reads the supplied count of optional doubles.
- **Effect** In the pinned Tcl executable, `uniaxialMaterial QzSimple2 1 2 100.0 0.02 0.1` segfaults. The same command succeeds with both optional values omitted or with an explicit zero dashpot appended. The crash's cause within the executable is unverified.
- **Strut** Accepts the argument form and uses the zero-initialized dashpot as the factory source prescribes.
- **Tests** `strut_parity_geo_qzsimple2_cyclic` supplies suction and an explicit zero dashpot.

## Cable overwrites its slack and taut shortcuts

- **Source** `material/uniaxial/CableMaterial.cpp:131–174`.
- **Effect** The stress assignments for fully slack and taut cables always get overwritten by the bisection result. At zero stress, the computed flexibility can be NaN and overwrite the zero tangent.
- **Strut** Uses the bisection result and evaluates the tangent with the same flexibility formula at every stress.
- **Tests** `strut_parity_material_cable` covers the bisection-backed response.

## OriginCentered commits extrema from rejected trials

- **Source** `material/uniaxial/OriginCentered.cpp:177–183` and `:214–236`.
- **Effect** The trial extrema only move outward when calculating a new trial. An earlier Newton trial can leave a larger extremum that subsequently becomes committed at a smaller converged strain.
- **Strut** Preserves the extrema over trial calls and restores them on explicit revert.
- **Tests** `strut_parity_material_origin_centered` exercises cyclic unloading and reloading from the stored extrema.

## FlagShape retains plastic history from a rejected trial

- **Source** `material/uniaxial/FlagShapeMaterial.cpp:129–134` and `:214–227`.
- **Effect** The elastic branch leaves trial plastic strain and backstress in place. A previous plastic trial can change the history committed by a subsequent elastic trial. Revert to last commit has no effect.
- **Strut** Preserves the trial history on elastic trials and on revert.
- **Tests** `strut_parity_material_flag_shape` cycles two flag-shaped springs through their elastic and plastic branches.

## Simplified J2 returns its current tangent as the initial tangent

- **Source:** `material/nD/SimplifiedJ2.cpp:448–454` and `material/nD/PlaneStressSimplifiedJ2.cpp:297–303`. Both return the trial tangent, which is a zero matrix before the first trial strain.
- **Effect:** A fresh material supplies zero stiffness to the SSP stabilization calculation. The simplified 3D model also exposes tensor shear strains through `getStrain` at `SimplifiedJ2.cpp:464–468`.
- **Strut:** Uses zero initial stiffness and skips SSP stabilization for these materials. The 3D strain recorder divides its engineering shear strains by two.
- **Tests:** `strut_parity_geo_simplified_j2_2d` and `strut_parity_geo_simplified_j2_3d`.

## J2 beam and plate fibers omit updates to some accepted parameters and history

- **Source:** `material/nD/J2BeamFiber2d.cpp:46–79` and `material/nD/J2BeamFiber3d.cpp:46–79` parse density but omit it from the material constructor. The elastic branches in `J2BeamFiber2d.cpp:168–174` and `J2PlateFibre.cpp:242–253` reset the trial plastic strains but keep the trial accumulated plastic strain.
- **Effect:** The beam fiber density argument has no effect. A plastic iteration followed by an elastic iteration can leave the rejected trial’s accumulated strain available for commit in the 2D beam and plate models.
- **Strut:** Reproduces the parsed-but-ignored beam fiber density argument and preserves the previous trial’s accumulated strain in the affected elastic returns.
- **Tests:** `strut_parity_geo_j2_beam_fiber_2d`, `strut_parity_geo_j2_beam_fiber_3d`, and `strut_parity_geo_j2_plate_fibre_shell`.

## UniaxialJ2Plasticity discards its material properties at construction

- **Source** `material/uniaxial/UniaxialJ2Plasticity.cpp:49–72,325–363`.
- **Effect** The factory requires four positional inputs but never reads them. The released Tcl and Py binaries report zero stress and tangent until the values are assigned through element material parameters. Those parameters are scoped to each element's copy.
- **Strut** Matches the released zero-property construction and implements the return mapping and pre-analysis parameter updates for direct truss and corotTruss materials. Parameter updates after the first analysis step and sensitivity analysis remain unsupported.
- **Tests** `strut_parity_material_uniaxial_j2` measures yielding and reversal of a parameterized truss alongside a second truss that shares the untouched factory material and stays at zero stress.

## HyperbolicGapMaterial skips initialization when replacing a zero Kmax

- **Source** `material/uniaxial/HyperbolicGapMaterial.cpp:105–118`.
- **Effect** The constructor substitutes `abs(Fult)/0.002` when `Kmax` is zero. An `else` attaches the state initialization to the branch where `Kmax` is already nonzero, so the substituted case can read uninitialized history.
- **Strut** Retains the executable's substitution and initializes the history deterministically.
- **Tests** `strut_parity_material_hyperbolic_gap` covers the initialized compression, unloading, and reloading branches with explicit nonzero stiffness.

## ImpactMaterial jumps in force when a step crosses the gap

- **Source** `material/uniaxial/ImpactMaterial.cpp:130–143`.
- **Effect** During initial loading, the closed-gap branch computes the stress increment from the committed strain, including the part of a step taken before contact. The open-gap branch still returns zero at the exact boundary. If a step lands within a floating-point rounding unit of the boundary, the solvers can choose different closure steps and produce different forces.
- **Strut** Uses the same committed-strain increment and exact boundary comparison.
- **Tests** `strut_parity_material_impact` uses a second gap of 0.0095 so the reversal path crosses it away from the 0.003 displacement increments. With the former gap of 0.009, the two solvers landed on opposite sides of the boundary on the second loading cycle.

## TriSurfaceLoad evaluates its mass before initializing the area vector

- **Source** `element/surfaceLoad/TriSurfaceLoad.cpp:194–207`, `:323–339`, and `:490–509`.
- **Effect** The mass routine uses an area vector calculated during force evaluation. An eigen query before the first force evaluation sees zero element mass even when the surface density is positive.
- **Strut** Computes the area from the initial nodal coordinates during assembly, so the surface mass is available to the initial modal query.
- **Tests** `test_surface_loads_use_initial_geometry_and_pattern_scale` compares static pressure forces. The query before force evaluation is outside that comparison.

## TriSurfaceLoad reads accelerations into the wrong residual entries

- **Source** `element/surfaceLoad/TriSurfaceLoad.cpp:347–369`.
- **Effect** The inertia-inclusive force routine copies one component per node into the first three entries of a shared scratch vector. It selects that component using the node index and subtracts the resulting diagonal mass product.
- **Strut** Uses its normal lumped-mass assembly for the three translational DOFs of each node. This can produce different transient response when the surface has positive density.
- **Tests** `test_surface_loads_use_initial_geometry_and_pattern_scale` exercises static pressure without added surface mass.

## Cable evaluates geometric strain with integer division

- **Source** `material/uniaxial/CableMaterial.cpp:199–213`.
- **Effect** In the root solve, the geometric strain coefficient is written as `1 / 24`, which evaluates to zero. The tangent still includes geometric flexibility because that formula uses the floating-point literal `12.`.
- **Strut** Uses zero geometric strain for the bisection and preserves the geometric term in the tangent.
- **Tests** `strut_parity_material_cable` uses nonzero effective weight to distinguish the executable's force response from one that includes geometric strain.

## Tcl RCTBeamSectionUniMat2d uses the mixed-material factory

- **Source** `material/section/TclModelBuilderSectionCommand.cpp:327–331` dispatches both names to `OPS_RCTBeamSection2d`. The mixed factory creates two parallel subsections with separate centroids in `material/section/integration/RCTBeamSectionIntegration.cpp:133–151`.
- **Effect** Both Tcl names require nD concrete and uniaxial reinforcement. The name containing `UniMat` still creates an nD shear response and centers the concrete and reinforcement independently.
- **Strut** Uses the mixed factory for both Tcl names and keeps the separate steel centroid and histories.
- **Tests** `strut_parity_geo_rct_beam` and `strut_parity_geo_rct_beam_tcl_uniaxial_name` exercise both aliases through yielding and reversal.

## LinearElasticGGmax reports six stress entries in two dimensions

- **Source** `material/nD/UWmaterials/LinearElasticGGmax.cpp:141–143` and `:239–241` allocate a six-component stress vector and change only the strain vector widths when the element switches the law to the two-dimensional formulation. The plane branch at `:302–310` fills the first three stress entries.
- **Effect** A plane quad reports its in-plane stresses followed by three zeros. Its strain recorder still has three components.
- **Strut** Emits that stress width for direct two-dimensional LinearElasticGGmax.
- **Tests** `strut_parity_geo_linear_elastic_ggmax_2d` checks the plane stress recorder and nodal response.

### ElasticMembraneSection density changes on copy

- **Source:** `SRC/material/section/LayeredMembraneSection/ElasticMembraneSection.cpp`, constructor and `getCopy`, and `SRC/element/mefi/MEFI.cpp`, constructor and `getMass`.
- **Effect:** The section constructor converts volumetric density to mass per area. Copying passes that mass per area through the same constructor, scaling it by thickness a second time. Each MEFI strip obtains one such copy.
- **Strut:** The section instance used by MEFI has mass per area equal to the supplied density times thickness squared. LayeredMembraneSection uses the sum of layer densities weighted by their thicknesses.
- **Case:** The MEFI eigenvalue regression in `tests/unit/test_native_tcl_elements.py` exercises the copied mass.

## MEFI transposes the inverse of its row-oriented Jacobian

- **Source** `element/mefi/MEFI.cpp:938–960`.
- **Effect** The inverse applied to the natural-coordinate derivatives has its off-diagonal entries interchanged. This changes the derivative mapping when the Jacobian has unequal off-diagonal entries, such as on a skewed panel.
- **Strut** Applies the same derivative mapping.
- **Tests** `test_mefi_integrates_unequal_strips_on_a_skewed_panel` compares the displacement, strains, and stress resultants on a skewed panel.

## MEFI shares the all-fiber recorder size across elements

- **Source** `element/mefi/MEFI.cpp:846–877`.
- **Effect** Separate static vectors for all-fiber stress and strain reports are sized using the first element that requests each report. Subsequent elements with smaller fiber counts can repeat stale values, and elements with larger counts can write beyond the vector.
- **Strut** Sizes the report for each element's own fiber count.
- **Tests** `test_mefi_integrates_unequal_strips_on_a_skewed_panel` checks the output width for a four-fiber element. Mixed fiber counts in the same recorder are outside that comparison.

## Rotating concrete retains crack status after a rejected trial

- **Source** `material/nD/OrthotropicRotatingAngleConcreteT2DMaterial01/OrthotropicRotatingAngleConcreteT2DMaterial01.cpp:880–892` restores the uniaxial state and strain extrema while the crack flag set at `:946–963` stays set.
- **Effect** When an unconverged trial crosses the cracking or peak compression strain, future trials and steps use zero Poisson ratios.
- **Strut** Keeps the crack flag across trial reverts while restoring the uniaxial state and committed extrema.
- **Tests** `strut_parity_geo_rotating_concrete_smeared_steel` exercises rotating principal strains, cracking, and reversal.

## The double-layer steel law adds shear stiffness to its initial tangent

- **Source** `material/nD/SmearedSteelDoubleLayerT2DMaterial01/SmearedSteelDoubleLayerT2DMaterial01.cpp:525–530` adds (10^{-5}) to the initial shear entry. The current tangent at `:458–474` lacks that term.
- **Effect** The initial stiffness can stabilize the two smeared directions while the remaining pure-shear mode has zero current stiffness.
- **Strut** Adds the regularization only to the initial tangent.
- **Tests** `strut_parity_geo_rotating_concrete_smeared_steel` exercises the double-layer material at a nonzero orientation.

## RCTBeamSection2d deformation recorders see the last evaluated integration point

- **Source** `material/section/ParallelSection.cpp:54,198–202,262–286`.
- **Effect** OpenSees stores the section deformation in a class-wide static buffer. Even when a recorder requests the first integration point, it sees the deformation most recently written to that buffer. The force response still uses the requested point's individual material histories.
- **Strut** Preserves each point's independent history and exposes the most recently evaluated deformation of the mixed section definition for deformation recorders. It keeps distinct definitions' recorder buffers independent.
- **Tests** `strut_parity_geo_rct_beam`, `strut_parity_geo_rct_beam_tcl_uniaxial_name`, and the mixed Python variant in `test_python_rct_beam_section` sample the first section of a five-point beam.

## GNG restores strain alone on revert

- **Source** `material/uniaxial/GNGMaterial.cpp:349–357`.
- **Effect** The material's trial strain returns to the committed value while stress and tangent still report the previous trial. Its committed demand and ratchet count are changed only by successful commits.
- **Strut** Preserves the same stress and tangent on revert, and records both committed counters.
- **Tests** `strut_parity_material_gng` records strain, force, stress, cumulative demand, and ratchet count during cyclic loading.

## GNG skips its initial yield strain when replacing a zero modulus

- **Source** `material/uniaxial/GNGMaterial.cpp:133–149`.
- **Effect** The constructor replaces a zero modulus with `abs(sigY)/0.002`, but initializes the yield strain only in the other branch. The first trial can read uninitialized yield strain.
- **Strut** Uses the substituted modulus and initializes the yield strain deterministically.
- **Tests** `strut_parity_material_gng` supplies explicit nonzero moduli and exercises yielding with two different ratchet pitches.

## InertiaTruss omits Rayleigh damping from its inertia force

- **Source** `element/truss/InertiaTruss.cpp:600–645`, `element/Element.cpp:211–231`, and `analysis/fe_ele/FE_Element.cpp:372–383`.
- **Effect** The inherited damping matrix can include the inertance through `alphaM`, but the element's inertia-inclusive residual does not apply that damping. The residual and the transient tangent then use different contributions.
- **Strut** Keeps the projected relative mass and omits its Rayleigh damping contribution. This matches the element's residual. With nonzero `alphaM`, Strut's tangent can produce a different iteration history.
- **Tests** `test_inertia_truss_projects_mass_and_acceleration_along_its_chord` compares the modal mass, transient displacements, and axial responses without Rayleigh damping.

## Concrete01WithSITC has different truss and fiber tension branches

- **Source** `material/uniaxial/Concrete01WithSITC.cpp:154–264,269–422`.
- **Effect** The strain-only call opens the crack at nonnegative strain. The combined stress-and-tangent call can keep a nonzero SITC stress at a nonnegative strain below the SITC cutoff. Both calls can also retain the preceding trial's regular unloading intercept.
- **Strut** Selects the same strain-only and combined-response branches and preserves the trial unloading intercept until an explicit revert.
- **Tests** `strut_parity_material_concrete01_sitc` uses a truss and `strut_parity_material_concrete01_sitc_fibers` uses a fiber section.

## SimpleFracture searches for compression in input-dependent increments

- **Source** `material/uniaxial/SimpleFractureMaterial.cpp:155–210`.
- **Effect** Opening a fracture triggers repeated trial calls on the child material with step size `abs(strain/1e4)` until stress is nonpositive. The search can loop forever if the decrement rounds to zero or the child cannot enter compression.
- **Strut** Uses the same sequence on a reachable crossing. It stops with a diagnostic when the input stops changing or the search reaches one million trials.
- **Tests** `strut_parity_material_simple_fracture` loads two steel springs through fracture, reversal, and compressive recovery.

## Nested plane-stress layered materials overwrite their parent's sums

- **Source** `material/nD/PlaneStressLayeredMaterial.cpp:114–115` stores stress and tangent in static vectors and matrices. The accumulations at `:273–306` clear them on entry even when another layered material is already accumulating into them.
- **Effect** A nested child clears the parent's preceding stress and tangent contributions. The parent then adds the child's result to itself. Density uses a local accumulator at `:222–229` and retains the original weights.
- **Strut** Reproduces the nested stress and tangent weighting and retains every child's trial history. It evaluates density using the original weights.
- **Tests** `strut_parity_geo_plane_stress_layered_quad` uses a nested wrapper and unequal layer weights.

## Skew-angle plane stress rebar returns misplaced tangent terms

- **Source** `material/nD/PlaneStressRebarMaterial.cpp:225–274` fills different locations in the current and initial tangents. In the current tangent, the self-assignment of `tangent(1,2)` leaves it zero after the matrix is cleared.
- **Effect** The skew-angle current tangent is nonsymmetric and differs from the derivative of its measured stress. The 0° and 90° branches give the exact uniaxial projections.
- **Strut** Mirrors both tangent matrices and applies the separate, correctly rotated stress transformation.
- **Tests** `strut_parity_geo_plane_stress_rebar_quad` exercises direct rebar and its interaction with an elastic layer under skew loading.

## Nested Parallel sections share their force and stiffness workspaces

`SRC/material/section/ParallelSection.cpp` allocates the resultant vector and tangent matrix for every instance in the same static `workArea`. When a child is itself a parallel section, it clears and fills this workspace. The parent then adds those entries to themselves. In `strut_parity_geo_parallel_elastic_sections`, two identical sets of axial, bending and shear springs give three times the single-set stiffness. Strut reproduces this accumulation for frame sections with matching response modes, including the axial truss case `strut_parity_geo_parallel_uniaxial_sections`.

## Quad4FiberOverlay projects physical strains along the natural chord

- **Source** `element/UWelements/Quad4FiberOverlay.cpp:165–179` and `:368–383`.
- **Effect** The fiber direction is normalized in the parent quadrilateral, then used to project strains whose derivatives are expressed in physical coordinates. The direction can differ from the physical chord in a non-square or distorted quadrilateral.
- **Strut** Uses the natural chord for the projection and the physical chord length for the integrated force, as OpenSees does.
- **Tests** `test_fiber_overlays_integrate_axial_stress_on_an_inclined_chord` uses a distorted quadrilateral.

## Brick8FiberOverlay offsets its integration points by a fixed distance

- **Source** `element/UWelements/Brick8FiberOverlay.cpp:132–157`.
- **Effect** The element offsets the two integration points from the endpoints using its normalized natural chord. When that chord's length differs from two, the points differ from the ordinary two-point Gauss positions along the chord.
- **Strut** Uses the same fixed offsets and equal weights.
- **Tests** `test_fiber_overlays_integrate_axial_stress_on_an_inclined_chord` exercises different natural coordinates on the two brick faces.

## ModElasticBeam2d ignores a final single-token mass flag

- **Source** `element/elasticBeamColumn/ModElasticBeam2d.cpp:119–147`.
- **Effect** The option loop runs only while two or more tokens remain. A final `-cMass` or `-lMass` token is skipped.
- **Strut** Uses the same option-loop condition for this factory.
- **Tests** `test_modified_elastic_beams_use_independent_bending_factors` requests consistent mass before the density option.

## nD InitStressMaterial ignores the supplied dimension

- Source: `SRC/material/nD/InitStressNDMaterial.cpp:74` parses the optional dimension but calls the scalar-stress constructor, which gets the constituent's type and order at lines 145–176. The element copy at lines 302–322 constructs a new wrapper and calibrates again on a copy of the constituent. `SRC/material/nD/PressureDependentElastic3D.cpp:266` preserves pressure history on that copy.
- Effect: passing dimension 2 with a three-dimensional pressure-dependent elastic constituent still calibrates three normal components. The copied pressure history changes the tangent used to calibrate the element's integration points.
- Strut: three-dimensional continuum wrappers use the constituent's order and repeat pressure-dependent calibration with the committed factory state before assembling the element.
- Parity case: `strut_parity_geo_initial_nd_stress`.

## Matrix link factories leave a nonfatal Tcl error result

`OPS_LinearElasticSpring` and `OPS_Inerter` in
`SRC/element/twoNodeLink/LinearElasticSpring.cpp` and `Inerter.cpp`
scan directions by trying to read the following option as an integer.
They reset the argument cursor without clearing Tcl's error text.
Consequently, a valid construction can return status zero and leave a
message such as `expected integer but got "-inertance"` in the Tcl result.
Strut stops scanning at the matrix option and returns an empty result on
success. The static and transient `test_matrix_links_transfer_coupled_basic_response`
cases compare the resulting analysis behavior.

## ReeseSoftClay backbone requires two extra input tokens

- **Source** `material/uniaxial/backbone/ReeseSoftClayBackbone.cpp`, `OPS_ReeseSoftClayBackbone`.
- **Effect** The factory checks for at least six remaining tokens, including the tag, then reads the tag and only three doubles for ultimate resistance, reference displacement and exponent. The two trailing tokens do not contribute to the curve.
- **Strut** Applies the same argument count and constitutive parameters.
- **Tests** `strut_parity_material_backbone_curves` exercises the six-token form in a cyclic truss.

## VuggyLimestone resistance drops to zero past the second branch

- **Source** `material/uniaxial/backbone/VuggyLimestone.cpp`, `getStress` and `getTangent`.
- **Effect** Resistance reaches diameter times shear strength at a displacement magnitude of 0.0024 times the diameter. Larger displacements return zero resistance and zero tangent in either direction.
- **Strut** Uses the same piecewise law, including its discontinuity.
- **Tests** `strut_parity_material_backbone_curves` crosses the threshold in both directions and records forces and tangents.

## SimpleContact3D starts open at zero gap and keeps an inconsistent multiplier residual

The constructor in `SRC/element/UWelements/SimpleContact3D.cpp` sets
`inContact = false`, even for a secondary node initially on the primary
face. The first commit can activate the element for the following step.
The open-state `getResistingForce()` uses the material's last normal
stress in the first multiplier row while `getTangentStiff()` gives that
row a unit diagonal. Strut reproduces both source behaviors.
The first step of `test_simple_contact3d_closes_and_reports_two_tangential_forces`
uses separate support while the contact is open. The second step activates
the multiplier and both friction directions.


## Matrix links require local y orientation between distinct one-dimensional nodes

The `setUp()` methods in `SRC/element/twoNodeLink/LinearElasticSpring.cpp`
and `Inerter.cpp` derive the default local y axis from the chord's second
coordinate, even when the model has only one spatial dimension.
The pinned Tcl binary terminates with an invalid-orientation error for
distinct 1D nodes unless a local y axis is provided.
Strut rejects that form and accepts explicitly oriented 1D links.
A pinned spring with stiffness 12 and inerter with inertance 3 yielded
the eigenvalue 4 with `-orient 1 0 0 0 1 0` on each element.

## Nested Series3D iterations share a strain correction buffer

- Source: `SRC/material/nD/Series3DMaterial.cpp:1100` stores iterative constituent strain corrections in a function-static list. At lines 1162–1169 it applies one correction at a time by calling each constituent's trial update.
- Effect: when a constituent is itself Series3D, it overwrites the parent corrections before the parent applies them to subsequent constituents.
- Strut: nested Series3D updates share the correction storage within each integration point to preserve this update order while keeping different integration points independent.
- Parity case: `strut_parity_geo_series_3d_nested`.

## ASDCoupledHinge3D changes the bending envelope as it commits a step

In `SRC/material/section/ASDCoupledHinge3D.cpp`, the factory sets the last two bending-point rotations to the supplied cap and postcap values. After a commit, `updateLaws` adds the current yield rotation to each of those values. On every individual parameter update, `Pinching4Material::updateParameter` in `SRC/material/uniaxial/Pinching4Material.cpp` evaluates and commits the same rotation again. Consequently a recorder can see a different post-commit bending moment from the one used to assemble equilibrium. Strut applies the updates in the same order and retains the numerical tangent from the trial evaluation. At construction the two z-axis cap expressions substitute 1.1 for `__N__`. Other expressions start with zero axial load. Strut mirrors that substitution and evaluates the later expressions with the current section forces. The cyclic `strut_parity_geo_asd_coupled_hinge` case and `test_coupled_hinge_point_domain` exercise these values.

## PlateFromPlaneStressThermal can reuse preceding layer thermal outputs

- **Source** `SRC/material/nD/PlateFromPlaneStressMaterialThermal.cpp:385` forwards thermal outputs by reference. The default callback in `SRC/material/nD/NDMaterial.cpp:232` reports a diagnostic and leaves them untouched. `SRC/material/section/LayeredShellFiberSectionThermal.cpp:479` reads those values without initialization.
- **Effect** With an ordinary elastic plane-stress constituent following a thermal plate layer, pinned OpenSees 3.8.0 reuses the preceding layer’s thermal tangent and elongation. When the wrapper is the first layer, the first Gauss point starts with negligible subnormal values. At subsequent Gauss points it reads the final layer's outputs from the previous point. The pattern repeats with each shell thermal load.
- **Strut** Initializes the output pair to zero for each shell thermal load and retains it across layers and Gauss points. The adapter retains its constant mechanical modulus and assigned transverse shear modulus.
- **Tests** `strut_parity_geo_shell_thermal_plane_wrapper` checks the carried values under an asymmetric temperature profile. `strut_parity_geo_shell_thermal_plane_first` exercises carry between Gauss points.

## PlateRebarThermal uses an inconsistent membrane tangent

- **Source** `SRC/material/nD/PlateRebarMaterialThermal.cpp:257` and `:275` write the current and initial tangent as `[c⁴,c³s,c²s²; c³s,c²s²,cs³; c²s²,cs³,s⁴]` times the uniaxial tangent. `SRC/element/shell/ShellMITC4Thermal.cpp:240` uses the section's initial tangent to determine its drilling stiffness.
- **Effect** The tangent differs from the derivative of the projected stress for inclined reinforcement, affecting the shell's fixed drilling stiffness as well as its Newton iterations.
- **Strut** Uses the published thermal wrapper’s tangent for both section assembly and the initial drilling calculation.
- **Tests** `strut_parity_geo_shell_thermal_rebar_wrapper` exercises a 30-degree Steel01Thermal layer.

## AC3D8 accepts AcousticMedium gamma and Rayleigh coefficients without using them

`AcousticMedium::getTangent()` and `getStress()` in
`SRC/material/nD/AcousticMedium.cpp` provide bulk modulus and the
density-scaled pressure gradient. The optional gamma is stored without
affecting these quantities. The `AC3D8HexWithSensitivity` factory in
`SRC/element/XMUelements/AC3D8HexWithSensitivity.cpp` exposes no impedance
options, and its `getResistingForceIncInertia()` omits Rayleigh and material
damping. Its `addInertiaLoadToUnbalance()` also leaves the pressure load
unchanged. Strut stores gamma but follows those assembly and load rules.
The skew acoustic brick test uses nonzero gamma and Rayleigh coefficients.
The upstream `setResponse()` returns no recorder response, including for
`force`. Strut likewise omits element recorder rows for AC3D8.

## Spatial wave element diagnostics and response registration

`AV3D4QuadWithSensitivity::computeDetJ()` in
`SRC/element/XMUelements/AV3D4QuadWithSensitivity.cpp` prints each surface
Jacobian determinant to standard output when it builds the damping matrix.
Strut calculates the same determinants without printing them.
`ASI3D8QuadWithSensitivity`, `AV3D4QuadWithSensitivity`, and
`VS3D4QuadWithSensitivity` each return a null element recorder response from
`setResponse()`, including for `force`. Strut likewise omits their element
recorder rows. The coupled spatial wave transient case compares the recorded
nodal displacement and pressure.

## UVC plane-stress and multiaxial tangents retain upstream approximations

- **Source** `SRC/material/nD/UVCplanestress.cpp:385–405` starts the tangent calculation with a zero exponential factor and uses that value for each term of its first kinematic sum. Both UVC nD tangent routines pass their own matrix to `Matrix::addMatrixTranspose`, whose column-ordered write at `SRC/matrix/Matrix.cpp:781–787` can read an entry already updated by the same call.
- **Effect** The plane-stress tangent uses a different kinematic factor from the local return map. Both nominally symmetrized tangents can keep different off-diagonal values.
- **Strut** Keeps the released tangent formulas and applies the transpose averaging in the same order.
- **Tests** `strut_parity_geo_uvc_3d` and `strut_parity_geo_uvc_plane` exercise cyclic plasticity with two backstress terms and isotropic softening.

## QzLiq1 uses shared constructor selection and caps the effective stress

- **Source:** `material/uniaxial/PY/QzLiq1.cpp:40–42,108–131,148–195,251–288`.
- **Effect:** The most recently constructed pile-tip spring selects the effective stress source for every QzLiq1 instance. Mixing time-series and adjacent-element constructors can make an earlier spring consult an uninitialized pointer. When the stage changes, the spring caps the current mean stress at the consolidation value before computing its pore pressure ratio. The base force includes a far-field dashpot and the scaled response adds the scaled dashpot force again.
- **Strut:** Uses each spring's declared stress source, and reproduces the pinned stress cap, power-law scaling and dashpot force on valid models.
- **Tests:** `strut_parity_geo_qz_liq1_time` and `strut_parity_geo_qz_liq1_soil` exercise both valid constructor forms, stage changes and cyclic loading.

## CorotTruss2 omits uniform-excitation loading from its own mass

`CorotTruss2::getMass()` in `SRC/element/truss/CorotTruss2.cpp` returns
translational lumped mass, but `addInertiaLoadToUnbalance()` is empty.
Strut uses the element mass in the tangent and dynamic residual and omits
its uniform-excitation load. `Truss2::addInertiaLoadToUnbalance()` in
`SRC/element/truss/Truss2.cpp` applies the corresponding excitation load.
The two variants have different displacements in the pinned uniform-excitation
test despite identical geometry and mass.

## TruncatedDP material recorders expose internal compression-positive tensors

- **Source** `SRC/material/nD/LinearCap.cpp:167–191` negates element strains and halves the shear components. The recorder handlers at `:317–365` return internal vectors directly. The element-facing `getStress` at `:638–650` restores the opposite stress sign and reduces the width in two dimensions.
- **Effect** A plane-strain material recorder writes six compression-positive components, including the out-of-plane stress. Its strain shear entry is tensor shear, half the engineering shear supplied by the element.
- **Strut** Uses the element-facing signs in equilibrium and the stored internal tensor convention for the material recorders.
- **Tests** `strut_parity_geo_truncated_dp_3d`, `strut_parity_geo_truncated_dp_2d`, and `strut_parity_geo_truncated_dp_corner`.

## SMA preserves the previous trial response at zero strain

- **Source** `SRC/material/uniaxial/SMAMaterial.cpp:86–285,315–330`.
- **Effect** The strain is assigned before the four strict direction tests. Zero strain and a strain exactly equal to the committed strain therefore leave the previous trial stress, tangent, and transformation fraction in place. Reverting to the last commit also leaves those trial values untouched.
- **Strut** Preserves the trial state at these points, including across a revert.
- **Parity** `strut_parity_material_sma`.

## ASD_SMA_3K leaves untouched trial fields in place between evaluations

- **Source** `SRC/material/uniaxial/ASD_SMA_3K.cpp:70–92,148–389,412–463`.
- **Effect** The factory accepts four properties and defaults beta to zero. The constitutive update reads activation flags from the previous trial, and a near-zero strain increment leaves the previous trial response untouched. In either linear range, a strain increment of exactly positive machine epsilon leaves the stress and tangent unchanged.
- **Strut** Mirrors the factory default, retains trial history between evaluations, and restores committed history on an explicit revert.
- **Parity** `strut_parity_material_asd_sma_3k`.

## ResilienceMaterialHR keeps trial reversal points during rollback

- **Source** `SRC/material/uniaxial/ResilienceMaterialHR.cpp:62–79,91–101,155–199,231–525`.
- **Effect** Trial updates and reverts restore the committed strain response and mode while retaining trial reversal points. A rejected trial can therefore affect the stress and tangent of the next trial. The initial trial tangent is zero while the reported initial stiffness is Ke.
- **Strut** Retains reversal points when evaluating or reverting a trial and distinguishes the initial trial tangent from initial stiffness.
- **Parity** `strut_parity_material_resilience_hr`.

## ResilienceLow reports a degrading tangent on its residual plateau

- **Source** `SRC/material/uniaxial/ResilienceLow.cpp:84–144,163–189,318–333,488–507`.
- **Effect** The stress is clamped at 55% of the peak stress, while the tangent remains the negative degradation stiffness. Trial evaluation restores some committed fields but retains reversal points and the two pinching stiffnesses. Both revert methods leave the response untouched.
- **Strut** Uses the reported degradation tangent and retains the trial fields across the material rollback.
- **Parity** `strut_parity_material_resilience_low`.

## ResilienceLow reads an uninitialized deformation extreme

- **Source** `SRC/material/uniaxial/ResilienceLow.cpp:53–75,84–99,163–173,323–353` constructs the material without initializing `CDi` and copies it into the trial deformation extreme. Post-peak response uses this extreme to calculate unloading and recovery stiffness.
- **Effect** The first post-peak reversal can depend on allocator contents. For example, after reaching a strain of 0.072 with `PY=10`, `DPmax=0.04`, `Pmax=20`, `Ke=1000`, and `Kd=50`, the pinned Linux binary reported an unloading tangent of 12.5 in one allocation layout and 518.9017951425553 with `MALLOC_PERTURB_=255`.
- **Strut** Initializes the deformation extreme to zero and applies the OpenSees updates and stiffness formulas from that initial state.
- **Parity** `strut_parity_material_resilience_low` exercises pre-peak reversals and the post-peak residual plateau. Post-peak reversals have no allocator-independent reference value.

## J2 thermal steel keeps its degraded stiffness during cooling below 100 °C

- **Source** `SRC/material/nD/J2PlasticityThermal.cpp:631–752` starts the thermal tangent output at 200 GPa and leaves the stored material moduli, yield stress and hardening untouched at or below 100 °C. The 900–1000 °C branch starts at 0.0675 times the initial moduli and subtracts an interpolation based on 0.00675 and 0.0045. `SRC/material/nD/PlateFiberMaterialThermal.cpp:246–321` updates the adapter's thickness strain after each 3D trial, including its final trial.
- **Effect** After cooling, the thermal load tangent can return to 200 GPa while mechanical response retains the last degraded values. The high-temperature modulus has a jump at 900 °C. At the iteration limit the final thickness correction can differ from the strain used for the reported stress.
- **Strut** Preserves the independent thermal and mechanical moduli, the interpolation constants, and the separately stored adapter thickness strain.
- **Tests** `strut_parity_geo_j2_plasticity_thermal` compares heated shell displacements, element forces and J2 fiber response.

`J2PlasticityThermal::plastic_integrator` at `SRC/material/nD/J2PlasticityThermal.cpp:516–552` initializes the consistency residual to 1.0. When 1e-8 times the current yield stress is at least 1.0, the return-map loop can skip every iteration even after the trial stress exceeds the yield surface. Strut uses the same initial residual. The thermal shell case uses a yield stress below that threshold and checks the residual fiber stresses after cooling.

The same routine divides viscosity by the signed domain time increment. A negative load increment changes the sign of the viscous contribution. `SRC/domain/domain/Domain.cpp:2046–2070` updates the increment after the load callbacks, so a thermal load reevaluates the previous strain with the preceding increment. Strut preserves both rules, and the thermal shell case exercises nonzero viscosity in both directions.

## DruckerPragerThermal has no thermal plate copy in OpenSees 3.8.0

- **Source** `SRC/material/nD/DruckerPragerThermal.cpp:286–303` accepts plane-strain and 3D copy names, the latter returning a `DruckerPrager3DThermal`. `SRC/material/nD/PlateFiberMaterialThermal.cpp:93` requests the unrecognized `3DThermal` name.
- **Effect** The factory works in normal continuum elements, with the same isothermal return map as DruckerPrager. A thermal plate adapter cannot wrap it.
- **Strut** Uses the Drucker–Prager continuum update and requires a compatible thermal base material for plate adapters.
- **Tests** `strut_parity_geo_drucker_prager_thermal` compares stress, strain, material state and displacement through cyclic shear after confinement.

## twoNodeLinkSection normalizes a zero chord and chooses orientation by token count

- **Source** `SRC/element/twoNodeLink/TwoNodeLinkSection.cpp:112–147` and `:1119–1144`.
- **Effect** The parser treats six or more remaining arguments after `-orient` as two vectors, even if an option follows a single vector. Coincident planar or spatial nodes without an explicit local x axis produce nonfinite transformations and a failed analysis.
- **Strut** Uses the same argument count and requires an explicit local x axis for coincident planar or spatial nodes.
- **Tests** The finite-length cases `strut_parity_elem_two_node_link_section` and `strut_parity_elem_two_node_link_section_3d` use nodal geometry for the orientation. A direct probe with coincident planar nodes confirmed the pinned solver returns analysis code `-3` with a nonfinite convergence norm.

## twoNodeLinkSection uses a partial P–Delta tangent

- **Source** `SRC/element/twoNodeLink/TwoNodeLinkSection.cpp:1374–1561`.
- **Effect** The P–Delta tangent differentiates the local transverse displacement terms while holding the section axial force fixed. Without a matching shear response code, it can retain a rotational tangent contribution whose corresponding force term is zero.
- **Strut** Uses the same force and tangent formulas.
- **Tests** `strut_parity_elem_two_node_link_section` and `strut_parity_elem_two_node_link_section_3d` exercise the force and tangent with both shear and bending response codes.

## BeamContact2Dp can engage on the first trial with initial contact disabled

- **Source** `SRC/element/UWelements/BeamContact2Dp.cpp:148–159` and `:413–435`.
- **Effect** The initial-contact switch clears the initial contact state. The first trial update recomputes contact solely from the projected gap and beam bounds, so a secondary node already at the contact surface can engage immediately.
- **Strut** Recomputes contact on each penalty trial using the same gap tolerance and beam bounds.
- **Tests** `strut_parity_elem_beam_contact_2dp` starts with contact disabled and applies normal and tangential loads from the first step.

## BeamContact2Dp loses length-scaled cohesion on its first material update

- **Source** `SRC/element/UWelements/BeamContact2Dp.cpp:292–294` scales cohesion and tensile strength. `SRC/material/nD/UWmaterials/ContactMaterial2D.cpp:406–424` restores their unscaled backups on the first trial with friction enabled.
- **Effect** The first trial can use the scaled tensile limit when clipping the penalty normal force, while friction uses the original material cohesion in that trial and subsequent trials.
- **Strut** Initializes the penalty tensile limit with the beam length, then uses the unscaled values once the material updates.
- **Tests** `strut_parity_elem_beam_contact_2dp_slide` uses a beam of length two and material cohesion one. The sliding force exceeds the Coulomb term by one.

## FiberInt selects a reinforcement model by numeric material tag

- **Source** `SRC/element/dispBeamColumnInt/FiberSection2dInt.cpp`, constructor, `setTrialSectionDeformationB` and `getInitialTangent`.
- **Effect** A tag above 1000 makes an ordinary fiber longitudinal reinforcement. All other tags give it two independent principal material states. If any strip has zero axial and shear strain, the section discards earlier strip resultants for that trial and returns the initial section tangent. Horizontal material copies use a stride equal to the number of horizontal bars.
- **Strut** Uses the original Tcl material tags before compaction, the same zero-strain branch and the same horizontal index convention.
- **Tests** `strut_parity_geo_fiber_int_2d` combines concrete tagged 10 with longitudinal and horizontal steel tagged 1002.

## dispBeamColumnInt chord deformation can corrupt the Tcl recorder

- **Source** `SRC/element/dispBeamColumnInt/DispBeamColumn2dInt.cpp`, `setResponse` allocates a three-entry vector for response 3. `getResponse` supplies all six entries from `LinearCrdTransf2dInt::getBasicTrialDispInt`.
- **Effect** The pinned executable wrote three zeros per row for a moving cantilever and then aborted or segfaulted at shutdown. Removing the chord recorder let the same 29 steps finish with exit status zero.
- **Strut** Reports the six local nodal displacement components through the element response without writing past an allocation.
- **Tests** The working recorder set in `strut_parity_geo_fiber_int_2d` measures the node displacements, forces and strip responses for that cantilever.

## ManzariDafaliasRO uses Ramberg–Osgood moduli at selected constitutive updates

- **Source** `SRC/material/nD/UWmaterials/ManzariDafalias.h:297–301` declares the base elastic modulus overloads without virtual dispatch. `SRC/material/nD/UWmaterials/ManzariDafaliasRO.cpp:157–204,251–336` invokes the subclass overload during initialization, shear reversal and after commit.
- **Effect** The base elastic and implicit predictors still call the original Manzari modulus. The explicit predictor can use moduli retained from an RO commit or reversal. A repeated trial at the committed strain also updates the first-shear reference ratio.
- **Strut** Preserves the base integrator dispatch and updates the subclass's moduli and reversal state in the same sequence.
- **Tests** `strut_parity_geo_manzari_dafalias_ro_brick` runs elastic confinement and plastic cyclic shear across two direction changes.

## Steel03 uses the committed hardening shift for the current reversal

- **Source** `SRC/material/uniaxial/Steel03.cpp:207–336`.
- **Effect** A reversal computes a new isotropic hardening shift after forming the yield intersection inputs from the previously committed shift. That new shift affects a subsequent reversal. The alternate curvature fit also evaluates `15/7` using integer division, and strain changes no larger than machine epsilon leave the prior trial response in place.
- **Strut** Uses the committed shifts in the intersection calculation, the integer-division coefficient in the alternate curvature fit, and the OpenSees strain increment threshold.
- **Parity** `strut_parity_material_steel03`.

## Tcl multipleNormalSpring reports an allocation failure for a valid command

- **Source** `SRC/element/TclElementCommands.cpp:2642–2649` leaves the construction call commented out and then checks the null element pointer.
- **Effect** Pinned Tcl 3.8.0 rejects both `multipleNormalSpring` and `MNS` even with valid material, round shape, and diameter.
- **Strut** Uses the working OpenSeesPy 3.8.0 factory as the reference.
- **Tests** The `multiple_normal_spring` OpenSeesPy parity case compares cyclic axial and bending steps with the working factory.

## BoucWenInfill mixes pre-update and post-update terms in its tangent

- **Source** `SRC/material/uniaxial/BoucWenInfill.cpp:153–324,352–369`.
- **Effect** Each local Newton iteration forms the tangent from the previous root and slip terms and from the newly updated damage. The derivative of the maximum displacement contributes only at a positive extreme because the comparison uses the signed trial strain. Reverting a trial restores the maximum displacement alone.
- **Strut** Preserves the combination of iteration terms, the signed comparison, and the trial state that survives rollback. Element recorders retain the tangent from the accepted material update.
- **Tests** `strut_parity_material_bouc_wen_infill` records element force, material stress, and tangent through reversals and extremes of both signs.

## IMKPeakOriented retains the trial tangent on rollback

- **Source** `SRC/material/uniaxial/IMKPeakOriented.cpp:124–139,388–394,473–516`.
- **Effect** Reverting restores force, displacement, and excursion history but leaves the latest tangent. A zero-increment evaluation keeps that tangent, and a zero secant tangent becomes `1e-6`.
- **Strut** Retains the previous trial tangent and applies the same zero-tangent replacement.
- **Tests** `strut_parity_material_imk_peak_oriented` records stress and tangent through cyclic loading, stiffness deterioration, and failure.

## zeroLengthRocking uses six matrix columns on spatial nodes

- **Source** `SRC/element/zeroLength/ZeroLengthRocking.cpp`, `setUp`, `update`, `getTangentStiff` and `getResistingForce`.
- **Effect** The rocking equations read component 2 of the relative displacement and write matrix entries 0 through 5 in both dimensions. In a 3D model that component is a translation, and those six force components belong to the first node. The orientation matrix assembled by `-orient` is unused in the rocking equations.
- **Strut** Applies those equations in the original component order and switches the rotational penalty at the same commit counters.
- **Tests** `strut_parity_elem_zero_length_rocking` exercises activation and deactivation. `strut_parity_elem_zero_length_rocking_3d` checks the spatial force and deformation vectors.

## zeroLengthImpact3D retains its last contact pressure history when the gap opens

- **Source** `SRC/element/zeroLength/ZeroLengthImpact3D.cpp`, `formResidAndTangent`, `KnANDpressure` and `commitState`.
- **Effect** An open contact returns zero force before updating the trial pressure or penetration. On recontact the compression law therefore starts at the last active trial. A sliding tangent also uses `1 - p1*p2` in its second diagonal tangential term.
- **Strut** Leaves the normal history untouched during separation and uses the same sliding tangent.
- **Tests** `strut_parity_elem_zero_length_impact_3d` exercises all four normal branches, separation, recontact and sliding in two directions.

## CapPlasticity uses a six-component material recorder in plane strain

- **Source** `SRC/material/nD/CapPlasticity.cpp:219–247,381–448` stores signed tensor strain and copies all six stress and strain components to the material response.
- **Effect** The stress and strain recorders use compression-positive normal components and tensorial shear even in plane strain. The element uses the usual tension-positive engineering convention for force assembly.
- **Strut** Preserves the recorder and element conventions.
- **Tests** `strut_parity_geo_cap_plasticity_brick` and `strut_parity_geo_cap_plasticity_quad` compare confined compression, tension and unloading with material stress, strain and hardening recorders.

`CapPlasticity::getStress` at `SRC/material/nD/CapPlasticity.cpp:949–976` scales the trial deviator by the ratio of the corrected and trial deviatoric norms. A trial exactly at the hydrostatic cap apex can divide zero by zero. Near a zero-volume-stiffness state the pinned brick can also return a successful analysis step with nonfinite stresses, as observed when extending the unloading in `strut_parity_geo_cap_plasticity_brick` by one step. Strut retains the source return-map divisions.

## BeamEndContact3Dp retains contact history across opening

`element/UWelements/BeamEndContact3Dp.cpp:292–310` clears the gap when contact opens. At commit, lines 232–239 compare that stored zero with a positive tolerance to determine whether the node was in contact. Strut uses the same clipped gap when updating contact history. The rotating beam in `strut_parity_elem_beam_end_contact_3dp` opens and then reloads the contact.

## YamamotoBiaxialHDR always returns its initial diagonal shear tangent

- **Source** `SRC/element/HUelements/YamamotoBiaxialHDR.cpp:546–557` assigns the same initial stiffness in both tangent branches, and `:694–700` inserts only its two diagonal shear entries.
- **Effect** The biaxial resisting force varies with deformation and the committed internal vector. Newton iterations keep using the initial uncoupled tangent after yielding and on load reversal.
- **Strut** Implements the history-dependent force law and supplies the constant tangent used by OpenSees.
- **Tests** `strut_parity_elem_yamamoto_biaxial_hdr` crosses the 180% shear hardening threshold and reverses both shear components in a rotated bearing.

## TDConcrete rounds creep history and coefficient products to single precision

- **Source** `SRC/material/uniaxial/TDConcrete.h:177–182`, `TDConcrete.cpp:215–228`, and the corresponding TDConcreteEXP, TDConcreteNL, TDConcreteMC10 and TDConcreteMC10NL history arrays and creep loops.
- **Effect** The materials round the historical times, stress increments and creep coefficients to single precision. The coefficient–stress product also uses single precision before the modulus division. The reference history arrays hold 5,000 entries.
- **Strut** Uses the same arithmetic and grows the history as steps commit.
- **Tests** `strut_parity_material_td_concrete` records separate mechanical, creep and shrinkage strains for all five materials through repeated creep toggles.

## LoadControl can accept creep evolution on a zero displacement correction

- **Source** `SRC/analysis/integrator/LoadControl.cpp:110–151` changes the domain time in `newStep` and updates the elements after the displacement correction. `SRC/convergenceTest/CTestNormDispIncr.cpp:120–165` checks the correction norm.
- **Effect** A sustained-load step can begin with a zero residual at the previous material state. The first correction can be zero even though the following material update changes creep and creates a new residual.
- **Strut** Uses the accepted TDConcrete response for the first LoadControl residual, then updates creep at the new domain time after the correction.
- **Tests** `strut_parity_material_td_concrete` and `strut_parity_material_td_concrete_fiber` use `NormUnbalance` to check equilibrium after the material update.

## TDConcrete retains the initial creep state until the first commit

- **Source** `SRC/domain/domain/Domain.cpp:470–474` updates each element as it is added. `SRC/material/uniaxial/TDConcrete.cpp:276–337,425–427` advances the trial counter on that update and resets it on commit.
- **Effect** In a model assembled at time zero, the first analysis step retains the initial creep and shrinkage values even when creep is enabled before loading.
- **Strut** Holds the initial time-dependent strains through the first accepted step and uses the committed history for subsequent evolution.
- **Tests** The TDConcrete material and fiber cases exercise creep after the first commit. A separate JSON probe enables creep before the first load step.

## getParamValue can read an uninitialized element parameter

`domain/component/ElementParameter.cpp:33–38` calls the `Parameter` constructor at `domain/component/Parameter.cpp:100–107`. That constructor leaves the numeric value unset. For example, registering `kr` on a rocking element supplies an update target but no initial value. In a pinned Tcl probe, reading that value before the first update aborted the process. `runtime/commands/domain/parameter.cpp:381–386` also dereferences a missing tag. Strut returns a query error in both cases. An explicit update supplies the value. The parameter and load query tests cover initialized parameters and removal.

## ConcreteMcftNonLinear5 uses asymmetric shear derivatives

- **Source** `SRC/material/nD/ConcreteMcftNonLinear5.cpp`, `getStress`, `c2tmd10` and `c2tmd11`. The near-axial branch passes 0.001 or 89.999 directly to trigonometric functions. The negative-shear derivatives apply a sign correction to `d11` for negative shear and retain the unsigned `d10`.
- **Effect** The tangent can be nonsymmetric and a small compressive strain at zero shear can produce a large shear stress increment. The response integrates the tangent over the increment from the committed point.
- **Strut** Preserves the branch angles, component signs and incremental stress update.
- **Tests** `strut_parity_geo_concrete_mcft_5` uses tensile and compressive fibers in a displacement-based beam and compares all three section resultants.

## ConcreteMcftNonLinear7 changes one tangent component below cracking

- **Source** `SRC/material/nD/ConcreteMcftNonLinear7.cpp:3147–3575`, `tangentstifness10`. Its positive-shear branch uses the linear tensile law below the cracking strain even when the tensile stress uses the unloading law. `getStress` also supplies off-diagonal tangent entries of 1 at exactly zero strain while the initial tangent supplies 0.
- **Effect** The shear tangent can be nonsymmetric and the zero-strain trial tangent differs from the initial tangent.
- **Strut** Uses the same branch for the shear-stress derivative with respect to axial strain and retains the separate initial and zero-strain trial tangents.
- **Tests** `strut_parity_geo_concrete_mcft_7` compares a force-based beam through shear reversal and tensile cracking.

`ConcreteMcftNonLinear7::setResponse` allocates five entries for `crackAngle` at `SRC/material/nD/ConcreteMcftNonLinear7.cpp:939–954` and `getResponse` supplies six at lines 2187–2195. The pinned executable can abort with heap corruption after recording this response. The Strut parity case uses section force, section deformation and displacement recorders.

## Concrete02Thermal loses compressive capacity on cooling in FiberSection2dThermal

- **Source** `SRC/material/section/FiberSection2dThermal.cpp:1425–1486` returns zero for the maximum fiber temperature. `SRC/material/uniaxial/Concrete02Thermal.cpp:376–550` uses it in the cooling interpolation.
- **Effect** The zero denominator produces nonfinite compression parameters when a planar fiber cools. The strain comparisons then fall through to the zero-stress tensile fallback.
- **Strut** Reproduces the cooling interpolation with the maximum temperature supplied by the planar section and uses the same tensile fallback.
- **Tests** The Concrete02Thermal heating and cooling probes verify the section resultants after a temperature reversal.

## Concrete02Thermal reevaluates zero strain increments

- **Source** `SRC/material/uniaxial/Concrete02Thermal.cpp:122–219`.
- **Effect** The thermal trial path recomputes stress and tangent when the trial strain equals the committed strain. A temperature change can update the response at a fixed mechanical strain.
- **Strut** Runs the Concrete02 history equations on every thermal trial.
- **Tests** `strut_parity_material_concrete02_thermal` holds axial deformation at zero while a gradient heats the section.

## Steel01Thermal distinguishes zero strain increments from tiny nonzero increments

- **Source** `SRC/material/uniaxial/Steel01Thermal.cpp:167–194` resets trial values to the committed state and reevaluates them when the mechanical strain increment equals zero or exceeds machine epsilon in magnitude. Lines 707–712 hold thermal elongation constant from just above 750 °C through 860 °C, while lines 655–671 continue to change the modulus and strength.
- **Effect** With constant thermal elongation, the first LoadControl correction can be small enough to satisfy `NormDispIncr` after the element update (`SRC/analysis/algorithm/equiSolnAlgo/NewtonRaphson.cpp:187–204`). Some fibers retain their committed stresses while others recompute them at the new temperature. A roundoff change can decide which fibers update and change the accepted reaction and displacement histories.
- **Strut** Preserves the same zero-increment and machine-epsilon tests, uses the previous tangent for the first LoadControl correction, and records the accepted response.
- **Cases** Thermal Gallery Example 3 records 941 rows in both engines and first differs during the elongation plateau. Pinned OpenSees 3.8.0 also records 941 rows with both Haswell and Sandy Bridge OpenBLAS kernels. At thermal load factor 0.674, the first support reaction is 29,622.7743 with Haswell and 30,000.0001 with Sandy Bridge. The corresponding midspan displacements are -417.8417 mm and -420.1901 mm.

## Thermal beam cooling applies an incremental force on the first residual

- **Source** `SRC/material/section/FiberSection2dThermal.cpp:565–644` forms the temperature load from the last fiber tangent and change in elongation. `SRC/element/dispBeamColumn/DispBeamColumn2dThermal.cpp:1202–1213` subtracts this load once.
- **Effect** The first LoadControl correction changes the rotation even when the subsequent Concrete02Thermal cooling response is zero.
- **Strut** Uses the previous fiber stress and tangent to form the incremental cooling residual before updating the trial response.
- **Tests** `strut_parity_material_concrete02_thermal` compares free rotation, section deformation and element forces through the cooling interval.

## ConcreteZBH updates committed confinement pressure during trial evaluation

- **Source** `SRC/material/uniaxial/ConcreteZBH_original.cpp:623–635` and `ConcreteZBH_smoothed.cpp:652–696` assign `flp` within the pressure iteration.
- **Effect** Later trials and rollback use the pressure from that iteration even when the trial strain and stress did not commit. The two variants also use different stopping tolerances and permit up to 21 pressure updates.
- **Strut** Preserves the pressure update and each variant’s stopping rule. Recorders use the accepted material response.
- **Tests** `strut_parity_material_concrete_zbh` crosses the confined envelopes repeatedly and records stress and tangent for the original, smoothed, and fitted variants.

## ConcreteZBH returns a step secant on its active confinement envelope

- **Source** `SRC/material/uniaxial/ConcreteZBH_original.cpp:634`, `ConcreteZBH_smoothed.cpp:665,694`, and `ConcreteZBH_fitted.cpp:620`.
- **Effect** The tangent on the active confinement or fitted envelope uses the last committed strain and stress. Its value depends on the size of the accepted strain increments. The smoothed and fitted variants switch to analytical tangents on their post-rupture branches.
- **Strut** Uses the same increment quotient, near-zero increment threshold and analytical branches.
- **Tests** `strut_parity_material_concrete_zbh` takes unequal increments through compression, rupture, unloading and reloading.

## N4BiaxialTruss divides one y displacement by the x side length

- **Source** `SRC/element/truss/N4BiaxialTruss.cpp:1187–1195` uses `oneOver2Lx` for the first diagonal's end-node y displacement in `epsYY`.
- **Effect** On a nonsquare rectangle, the transverse strains and the `ConcretewBeta` degradation factors differ from the strains calculated with the y side length.
- **Strut** Keeps the original x denominator for this term and passes the resulting transverse strain to each material copy.
- **Tests** `strut_parity_elem_n4_biaxial_truss` compares both diagonal stresses, axial strains and beta histories in a 2:1 rectangle.

## N4BiaxialTruss returns zero for its scalar axial force and deformation responses

- **Source** `SRC/element/truss/N4BiaxialTruss.cpp:1266–1281` registers scalar responses 2 and 3. The switch at `:1318–1330` implements only response 1.
- **Effect** Axial and basic force, local force, and basic deformation recorder aliases produce one zero per sample. A material response instead forwards to both independent material copies.
- **Strut** Returns the same scalar zeros and preserves the order of the two material responses.
- **Tests** `strut_parity_elem_n4_biaxial_truss` samples both scalar responses and the composite material responses under changing forces.

## N4BiaxialTruss projects both damping tangents along the first diagonal

- **Source** `SRC/element/truss/N4BiaxialTruss.cpp:679–705` projects the second damping block with `cosX`. `:785–809` uses `cosX2` for the second resisting force.
- **Effect** The second diagonal's damping tangent can project in a different direction from its actual rate-dependent resisting force.
- **Strut** Uses the original damping tangent when forming the Newton transient tangent and uses each diagonal's actual direction for rate and resisting force.
- **Tests** `strut_parity_elem_n4_biaxial_truss_spatial` uses damping in both diagonal material copies and excites the two blocks differently in three dimensions.

## The reinforced concrete plane-stress models reuse a modified principal strain

- **Source** `SRC/material/nD/reinforcedConcretePlaneStress/ReinforcedConcretePlaneStress.cpp:1080–1405` and `FAReinforcedConcretePlaneStress.cpp:1198–1468`.
- **Effect** The concrete projection overwrites the first principal strain before using it to compute the second. The tangent and reinforcement instead use the ordinary matrix product. Both models replace their computed concrete damage and softening factors with fixed inputs, and the rotating-angle model replaces its computed shear modulus with 0.01.
- **Strut** Preserves the distinct concrete and tangent projections, the fixed concrete inputs and the rotating-angle shear modulus.
- **Tests** `strut_parity_geo_rc_plane_stress` and `strut_parity_geo_fa_rc_plane_stress` compare the three stress and strain components and element forces through reversal.

The angle search in `FAReinforcedConcretePlaneStress.cpp:840–897` evaluates both sides of the current angle even if the first side has converged. That second evaluation determines the stored state unless the search exhausts all candidates. Strut preserves the trial evaluation order.

## ConcreteZ01 reads wall variables before standalone compression initializes them

- **Source** `SRC/material/nD/reinforcedConcretePlaneStress/ConcreteZ01.cpp:63–76,256–290,565–620,1040–1050`. Construction initializes `itap`, `zeta` and transverse strain. The wall response supplies `X`, `K` and `D` after construction.
- **Effect** Standalone compression can depend on allocator contents. In the pinned truss probe, a strain of -0.00025 produced stresses of approximately -3.3e181 with the default allocator invocation and -4.2e-153 with a perturbed allocator. The reinforced plane-stress wrapper supplies all five inputs before each constitutive evaluation.
- **Strut** Initializes the standalone point with the standard wall inputs and evaluates the wrapper with its explicit inputs.
- **Tests** The two reinforced plane-stress parity cases exercise ConcreteZ01 through the wall response. Standalone compression has no allocator-independent parity value.

## Tcl BeamContact3D and BeamContact3Dp cannot resolve a valid beam transformation

- **Source** `SRC/runtime/commands/modeling/geomTransf.cpp:535` inserts the transformation in the Tcl model builder. The element factories in `SRC/element/UWelements/BeamContact3D.cpp:103–109` and `BeamContact3Dp.cpp:98–104` use the separate legacy `OPS_getCrdTransf` registry.
- **Effect** The pinned Tcl factories reject the transformation tag in a valid mixed-DOF model. Pinned OpenSeesPy 3.8.0 constructs both variants.
- **Strut** Resolves the transformation from its model builder and uses OpenSeesPy for numerical parity.
- **Tests** The `beam_contact_3d` and `beam_contact_3dp` OpenSeesPy cases compare rotation, displacement, slip, and force histories through opening and re-contact.

## Steel02Thermal updates yield points during the thermal trial and reverses only on cooling

- **Source** `SRC/material/uniaxial/Steel02Thermal.cpp:273–415`.
- **Effect** The material moves stored yield points as the modulus and yield strength change. Only a trial cooler than the previous evaluated temperature enters the reversal branch. A second evaluation at the same temperature can therefore change which reversal state is accepted. An axial probe can also produce nonfinite values at a singular intersection.
- **Strut** Updates the yield points and uses the previous evaluated temperature for reversal. The thermal law uses the reference power operation, and the native Tcl tester renders signed nonfinite values.
- **Tests** `strut_parity_material_thermal_steels` cycles Steel02Thermal alongside the Eurocode steels. `test_steel02_thermal_singular_reversal_tcl_reply` compares the singular result with pinned Tcl.

## Eurocode thermal steels can carry a previous stress direction through a temperature change

- **Source** `SRC/material/uniaxial/SteelECThermal.cpp:195–342` and `StainlessECThermal.cpp:255–414`.
- **Effect** The stress sign can follow the committed loading direction when temperature changes during trial evaluation. Both laws then update their stored temperature before commit. The stainless law overwrites the computed tangent with `1e11`.
- **Strut** Preserves the trial temperature updates, distinct temperature thresholds, and the stainless tangent.
- **Tests** `strut_parity_material_thermal_steels` checks the element and section forces across heating, cooling, and reheating for the carbon standards and stainless grades.

## StainlessECThermal leaves the last high-temperature table entries uninitialized

- **Source** `SRC/material/uniaxial/StainlessECThermal.cpp:488–613` declares 12 values per grade, copies 11, and interpolates through the last slot.
- **Effect** Above a temperature increment of 1080 degrees, the pinned result can depend on stack contents.
- **Strut** Uses the final row declared in the source.
- **Tests** `strut_parity_material_thermal_steels` compares values within the initialized range.

## StainlessECThermal assigns the yield strength while checking the initial stress

- **Source** `SRC/material/uniaxial/StainlessECThermal.cpp:227–251`.
- **Effect** For nonzero yield strength, initial stress at or above the yield magnitude selects an initial strain of `±0.02`.
- **Strut** Uses the same initial-strain result.
- **Tests** `test_thermal_steel_axial_cycles` compares the optional initial-stress form, including values above yield in both directions.

## The rotating prestressed concrete panel factory reads two extra integers

- **Source** `SRC/material/nD/reinforcedConcretePlaneStress/PrestressedConcretePlaneStress.cpp:38–76`.
- **Effect** The factory reads six integers after density and uses only the first four as constituent tags. The documented four-tag Tcl command rejects ordinary noninteger angle arguments.
- **Strut** Both command frontends consume the two unused integers. Native JSON stores the four meaningful tags, and its Tcl export supplies two zero integers.
- **Test** `strut_parity_geo_prestressed_concrete_plane_stress` supplies the two integers and compares the panel response through load reversal.

## Prestressed panel softening can produce a negative square-root radicand

- **Source** `SRC/material/nD/reinforcedConcretePlaneStress/FAPrestressedConcretePlaneStress.cpp:1380–1404` and `ConcreteZ01.cpp:106–128`.
- **Effect** The prestressed wrappers pass a signed transverse angle to the fourth wall parameter. When ConcreteZ01 interprets that input as a divisor, a negative radicand can leave its softening value undefined. Comparisons with that value are false, which can keep the constitutive point on its unloading branch.
- **Strut** Preserves the signed wall input, the undefined softening and the comparison order.
- **Test** A 15-step prescribed biaxial diagnostic for `FAPrestressedConcretePlaneStress` checks the resulting stress branch and fixed-angle search.

## The fixed-angle four-steel prestressed panel uses two different input shear transforms

- **Source** `SRC/material/nD/reinforcedConcretePlaneStress/FAFourSteelPCPlaneStress.cpp:892–894,1212–1214`.
- **Effect** The initial angle estimate uses the first tendon angle's cosine for both tendon shear offsets. Each candidate stress evaluation uses the cosine of each tendon angle.
- **Strut** Applies the two transforms at their respective stages.
- **Test** `strut_parity_geo_fa_four_steel_pc` uses two nonzero prestress offsets with unequal tendon angles.

ConcreteL01 has the same uninitialized standalone wall variables as ConcreteZ01. Both models receive explicit wall inputs inside the reinforced concrete panels. Strut uses initialized wall inputs for standalone ConcreteL01, with its own initial and compressive moduli.

## ConcreteECThermal retains the reduced tensile softening slope on cooling

- **Source** `material/uniaxial/ConcreteECThermal.cpp:273–404` and `:523–600`.
- **Effect** Cooling below 80 degrees restores the original tensile strength while preserving the last tensile softening modulus. In the tensile softening range the reported tangent is one tenth of the slope used in the stress equation. The initial tangent query uses `2 fc / epsc0`, while the tensile and unloading branches use `1.5 fc / epsc0`.
- **Strut** Preserves these trial updates and both stiffness expressions.
- **Tests** `strut_parity_material_concrete_ec_thermal` checks a nonuniform heating, cooling and reheating history, and `test_concrete_ec_thermal_axial_cycles` checks the axial envelope and unloading tangent.

## Bond_SP01 remembers the opposite slip in the committed state during its first trial

- **Source** `material/uniaxial/Bond_SP01.cpp:226–243`.
- **Effect** The first trial seeds the opposite slip extremum in the committed variables while leaving the trial extremum alone. A subsequent trial can observe the committed seed before an accepted step replaces it.
- **Strut** Replicates the committed seed and the cyclic slip branches for both factory spellings.
- **Tests** `strut_parity_material_bond_sp01` cycles both spellings and records their strains, stresses, and tangents through yielding and saturation.

## quadWithSensitivity omits shear from its element-level stresses response

- **Source** `SRC/element/fourNodeQuad/FourNodeQuadWithSensitivity.cpp:1027–1065` allocates eight entries for four integration points and records only the first two components at each point.
- **Effect** The element-level `stresses` response exposes the two normal stresses. The point-level `material $point stress` response includes shear. The element does not register aggregate `strains`.
- **Strut** Keeps the two different response shapes and exposes point-level strains.
- **Tests** The quadrilateral sensitivity case checks aggregate and point responses under combined pressure and in-plane nodal loading.

## quadWithSensitivity pressure parameter leaves its initial reported value unset

- **Source** `SRC/element/fourNodeQuad/FourNodeQuadWithSensitivity.cpp:1075–1077` adds the element to the parameter without setting its initial value. `:1100–1102` updates the actual element pressure and its equivalent nodal forces.
- **Effect** `getParamValue` can return an uninitialized value before the first update.
- **Strut** Initializes the parameter value to zero and applies explicit updates to the pressure loading.
- **Tests** The pressure update case checks resisting forces after an explicit update.

## Tcl computeGradients does not compute after the current sensitivityAlgorithm command

- **Source** `SRC/tcl/commands.cpp:1362–1377` activates the sensitivity option on the analysis integrator. It leaves the legacy sensitivity algorithm pointer unset. `:8672–8679` invokes that legacy pointer only when present.
- **Effect** Tcl accepts `-computeByCommand` and returns success from `computeGradients` without changing nodal gradients. The OpenSeesPy command directly calls the analysis integrator and does compute gradients.
- **Strut** Reproduces the runtime-specific behavior for the continuum sensitivity commands.
- **Tests** A static brick probe checks automatic Tcl gradients, zero explicit Tcl gradients, and nonzero explicit OpenSeesPy gradients.

## KikuchiBearing square section with zero lambda produces nonfinite spring weights

- **Source** `SRC/element/HUelements/KikuchiBearing.cpp:694–724` sets each square distribution term proportional to lambda squared and normalizes by their mean. The parser accepts zero in `:275–279`.
- **Effect** With a square cross section and `-lambda 0`, the weight mean is zero. The normalized spring weights become nonfinite and the pinned Newton solver fails on the first step.
- **Strut** Uses the same distribution and normalization. The cyclic square parity case uses positive lambda.
- **Tests** An isolated variant of `elem_kikuchi_bearing_square` with zero lambda reproduced first-step failure in pinned Tcl.

## MultiaxialCyclicPlasticity ignores viscosity and the material-stage command

- **Source** `SRC/material/nD/cyclicSoil/MultiaxialCyclicPlasticity.cpp:103–133,812–822` and `MultiaxialCyclicPlasticity3D.cpp:132–139`.
- **Effect** The constructor stores viscosity, and the active constitutive integration never reads it. The pinned `updateMaterialStage` command reports no effect for this material, leaving its default plastic stage active.
- **Strut** Accepts the optional viscosity and material-stage command while preserving the default plastic response.
- **Tests** `strut_parity_geo_mcp_brick` supplies a nonzero viscosity. `strut_parity_geo_mcp_plane_strain` issues the no-effect stage update and then cycles through shear reversals.

## Kikuchi–Aiken trial retries retain the envelope coefficients

- **Source** `material/uniaxial/KikuchiAikenHDR.cpp:334–486,635–679` and `material/uniaxial/KikuchiAikenLRB.cpp:247–416,545–579`.
- **Effect** Trial evaluations can advance the maximum strain and leave the elastic branch before commit. Explicit reversion restores the committed strain limits and reversal index while keeping the envelope coefficients and the reversal arrays last written during trial evaluation.
- **Strut** Preserves trial changes across repeated evaluations and restores the same fields on explicit reversion.
- **Tests** `strut_parity_material_kikuchi_aiken` compares cyclic truss responses. `test_kikuchi_aiken_axial_cycles` compares the ordinary history and sequences with two uncommitted trials between commits.

## Kikuchi–Aiken bisection can stop making progress

- **Source** `material/uniaxial/KikuchiAikenHDR.cpp:989–1015` and `material/uniaxial/KikuchiAikenLRB.cpp:900–923`.
- **Effect** The solve has no stagnation check if the correction factors make the target unreachable. Once the two floating-point endpoints have no representable midpoint, the loop can run indefinitely.
- **Strut** Stops at the final representable midpoint, subject to the source's coefficient limit.
- **Tests** `strut_parity_material_kikuchi_aiken` and `test_kikuchi_aiken_axial_cycles` cover the determinate fits.

## ECC01 reports a constant compression tangent before peak strength

- **Source** `material/uniaxial/ECC01.cpp:131–150,553–653,671–703`.
- **Effect** The compressive prepeak response uses a nonlinear stress formula with the initial slope as its reported tangent. Unloading branches can preserve the preceding trial response when the reversal denominator is zero. A trial also advances the strain extrema before commit.
- **Strut** Keeps the reported tangent and trial history updates. Explicit reversion restores the committed extrema and reversal state.
- **Tests** `strut_parity_material_ecc01` and `test_ecc01_axial_cycles` exercise the prepeak response, unloading and reloading.

## Cast fuse reversals read the preceding trial stress and shadow the committed bounds

- **Source** `material/uniaxial/Cast.cpp:231–421,447–519`.
- **Effect** The reversal branch uses the prior trial stress to decide whether to map the committed force through the cosine correction. The negative reversal uses the original strain bound, and the positive reversal can update its local bound for that trial. Shadowed local variables leave both committed bounds at their initial values. Both directions use the `a2` divisor.
- **Strut** Preserves the previous-trial stress test, local bounds, and directional force correction.
- **Tests** `strut_parity_material_cast` compares both command names. `test_cast_axial_cycles` compares both single-trial commits and multiple-trial sequences.

## Cast fuse factory reads extra arguments beyond its fixed parameter array

- **Source** `material/uniaxial/Cast.cpp:62–87`.
- **Effect** The factory only checks that it has at least 14 numerical terms, then uses the unchecked remaining count to fill a 14-element buffer.
- **Strut** Accepts the 14-term signature.
- **Tests** `strut_parity_material_cast` uses the supported signature in both spellings.

## pyUCLA calculates its tangent after changing its stresses

- **Source** `SRC/material/uniaxial/pyUCLA.cpp`, `setTrialStrain`, `projectStressTangent`, and `revertToStart`.
- **Effect** Both one-sided springs use the same stress projection. Their tangents use the projected stress, so the reported tangent can differ from the derivative of the reported force. The constructor also reads the modulus before the first trial sets it.
- **Strut** Reproduces the two projections and uses the modulus from the first trial as the initial modulus. The soil type is accepted and has no effect in the pinned law.
- **Tests** `strut_parity_material_py_ucla` exercises both command spellings through forward and reverse yield.

## ASDPlasticMaterial3D uses the substep-start internal variables for RK45 hardening increments

- **Source** `SRC/material/nD/ASDPlasticMaterial3D/ASDPlasticMaterial3D.h:3194–3323,3341–3374`.
- **Effect** RK45 uses the intermediate stage variables to calculate the plastic multiplier. The hardening derivative used to update each variable starts from the substep state even for intermediate stages. The fourth-order estimate also omits the seventh stage.
- **Strut** Uses the same derivative states and error estimate for the supported RK45 configurations.
- **Tests** `strut_parity_geo_asd_plastic_rk45` and `strut_parity_geo_asd_plastic_armstrong_frederick`.

## ConcreteSakaiKawashima trial states depend on uninitialized committed memory

- **Source** `material/uniaxial/ConcreteSakaiKawashima.cpp:44–67,101–195` and `material/uniaxial/c14-SK-M.f:172–198,398–417`.
- **Effect** The constructor initializes trial history but leaves committed strain, stress, tangent and branch fields uninitialized. The first strain trial immediately reads those fields. The commit function never writes the committed strain or stress. With `30000 -30 -0.002`, pinned Tcl 3.8.0 reports stress `-5.9405940594` and tangent `29114.792667` at strain `-0.0002` under ordinary allocation. The same probe under `MALLOC_PERTURB_=1` reports zero stress and tangent.
- **Strut** Uses explicit zero initialization for the undefined committed inputs. This selects the Mander compression envelope, zero tensile response, and the preceding committed tangent at zero strain. Explicit reversion restores zero to the reported strain and keeps the most recently evaluated stress, following the pinned wrapper.
- **Tests** A pinned `testUniaxial` probe reproduced different 26-step histories at allocator fills 0, 1, 85, and 255. GDB zeroed the uninitialized slots in the pinned binary at the first trial before collecting the expectations for `test_concrete_sakai_kawashima_zero_initialized_history` and the 184-step truss comparison. The live truss regression now disables the glibc thread cache and sets the allocation perturbation byte to 255 for OpenSees only. This zero-fills newly allocated blocks. The same 184 rows matched with each of four different parent allocator settings.

## SPSW02 can ignore an optional curvature argument

- **Source** `material/uniaxial/SPSW02.cpp:71–96,180–252`.
- **Effect** The option parser starts its counter two words ahead of the argument count. A trailing `-R value` pair by itself leaves the default curvature of 50 in effect. With both `-R` and `-Damage`, the longer option tail allows the parser to consume the curvature.
- **Strut** Uses the same option-count condition.
- **Tests** `test_spsw02_axial_cycles` exercises the lone curvature option with the geometric input and both options with direct properties.

## SPSW02 commits strength degradation after computing the trial force

- **Source** `material/uniaxial/SPSW02.cpp:549–622`.
- **Effect** On an accepted tension-to-compression crossing, damage can reduce the compressive strength before the next trial. Evaluating the accepted strain again would use that new strength and can also change the reported tangent.
- **Strut** Uses the accepted trial response for truss recorders and applies the strength update at commit.
- **Tests** `strut_parity_material_spsw02` records both direct and geometric panel input, including the strength change with active energy degradation.

## FRCC trial failure flags persist across rejected trials

- **Source** `material/uniaxial/FRCC.cpp:76–125,207–218,703–797`.
- **Effect** The constructors and ordinary restore routines leave the failure flags unspecified. A trial beyond the tensile crack limit sets the tensile flag and clears the compression flag. A trial beyond the compressive limit sets both. These updates survive explicit reversion.
- **Strut** Initializes both flags to zero and preserves the trial updates across reversion.
- **Tests** `strut_parity_material_frcc` and `test_frcc_axial_cycles` cover cyclic degradation and the trial-state rules.

## E_SFI_MVLEM_3D skips the horizontal reinforcement ratio when Eave is supplied

- **Source** `SRC/element/mvlem/E_SFI_MVLEM_3D.cpp:389` initializes the panel ratios to zero. `:663–688` copies the FSAM horizontal steel ratios only when the out-of-plane modulus was omitted. `:851` uses those ratios to calculate the horizontal panel strain.
- **Effect** Supplying `-Eave` changes the horizontal panel strain law in addition to setting the elastic modulus.
- **Strut** Uses the initialized zero ratio in the closed-form strain calculation when a positive modulus was supplied.
- **Tests** The E_SFI_MVLEM_3D cyclic cases compare default and explicit-modulus displacement, force and panel histories.

## Nonlinear thermal DK shells handle the first two thermal evaluations differently

- **Source** `SRC/element/shell/ShellNLDKGQThermal.cpp:1738–1760` skips setting section deformation on the first two residual or tangent evaluations after applying a thermal load. `SRC/element/shell/ShellNLDKGTThermal.cpp:1873–1897` sets it on both branches.
- **Effect** Both shells subtract the pending thermal membrane and bending resultants during these two evaluations. The quadrilateral does so using its previous section trial strain, while the triangle sets its current strain before subtracting them.
- **Strut** Uses the corresponding section trial behavior when the thermal correction is active.
- **Tests** The cyclic quadrilateral and triangle parity cases exercise the thermal load changes and compare displacement, force, section and fiber histories.

## ShellNLDKGTThermal applies the ordinary thermal action at three of four points

- **Source** `SRC/element/shell/ShellNLDKGTThermal.cpp:1241–1252` sends the profile to the first three section copies. Its residual and tangent loop uses all four sections at `:1759–1764`.
- **Effect** The fourth section stays cold under an ordinary `-shellThermal` element load. Its initial material stiffness contributes to the shell response throughout the analysis.
- **Strut** Applies an ordinary thermal profile to three section copies and keeps the fourth at its initial temperature.
- **Tests** The triangle heating and cooling fixture records all four sets of section stresses and strains.

## ShellNLDKGQThermal passes a ninth slot to its section deformation

- **Source** `SRC/element/shell/ShellNLDKGQThermal.cpp:1731–1745` creates a nine-entry section deformation and writes 111 to the ninth entry for element tag 1 at integration point 2. Its aggregate strain recorder reads only the first eight entries at `:519–534`.
- **Effect** A `material 2 deformation` recorder for element 1 includes the ninth marker. Aggregate `strains` retains eight entries per point.
- **Strut** Preserves the section recorder width and marker alongside the eight-component aggregate.
- **Tests** The quadrilateral heating and cooling fixture compares both recorder forms.

## E_SFI computes horizontal panel strain without a reinforcement-ratio correction

- **Source** `SRC/element/mvlem/E_SFI.cpp:1165–1170` uses a constant factor of 1.0 in the closed-form horizontal strain law.
- **Effect** The horizontal reinforcement ratio affects the FSAM response through the constituent stress law. It contributes no additional factor to the panel strain under a fixed shear deformation.
- **Strut** Uses the constant factor for this two-dimensional element.
- **Tests** `strut_parity_elem_e_sfi_cyclic` compares panel strain and stress histories using nonzero, unequal reinforcement ratios.

## E_SFI returns an undefined curvature for a single panel

- **Source** `SRC/element/mvlem/E_SFI.cpp:435–442` divides the difference between the first and last panel axial strains by the distance between their centers.
- **Effect** A single panel makes both terms zero and produces NaN.
- **Strut** Returns NaN for the single-panel curvature recorder. The cyclic two-panel case compares the finite response.

## E_SFI omits element mass from the uniform-excitation load

- **Source** `SRC/element/mvlem/E_SFI.cpp:1062–1074` supplies lumped end-node mass, while `:1100–1103` leaves the inertia load unchanged.
- **Effect** Element mass contributes to the integrator's mass and Rayleigh damping. Uniform-excitation loads use nodal mass contributions and skip the E_SFI element mass.
- **Strut** Keeps the wall mass in the integrator and subtracts it from the uniform-excitation mass used to form the load. The cyclic case uses static loading.

## SAWS backbone tangent uses the reload point

- **Source** `material/uniaxial/SAWSMaterial.cpp:359–408`.
- **Effect** On post-yield loading inside the exponential backbone, the force is evaluated at the trial displacement. The factor used for tangent is then partially overwritten with the factor from the reload displacement before the tangent is assembled.
- **Strut** Computes force and tangent with the same ordering.
- **Tests** `test_saws_axial_cycles` and `strut_parity_material_saws` cover post-yield loading and cyclic reversals.

## SAWS intersection search can loop indefinitely

- **Source** `material/uniaxial/SAWSMaterial.cpp:258–285`.
- **Effect** The first trial bisects the interval from zero to twice the peak displacement without checking for a sign change. It stops only when the residual is at most `1e-6`. Inputs without a crossing in that interval can hang.
- **Strut** Uses the same intersection search for step parity.
- **Tests** `strut_parity_material_saws` uses parameters with a crossing in the interval.

## ASDPlasticMaterial3D Drucker–Prager yield uses fixed cohesion

- **Source** `SRC/material/nD/ASDPlasticMaterial3D/YieldFunctions/DruckerPrager_YF.h:21–79`.
- **Effect** The yield function subtracts the fixed `DP_xi_c` parameter. The consistency multiplier also includes the hardening derivative of the evolving `DP_cohesion` variable. The stored stress normal divides the deviatoric part by the square root of the second invariant, which is twice its mathematical derivative.
- **Strut** Uses the same fixed cohesion, hardening contribution and normalization.
- **Tests** `strut_parity_geo_asd_plastic_drucker_prager` and `strut_parity_geo_asd_plastic_drucker_prager_von_mises`.

## ASDPlasticMaterial3D Forward Euler exits before computing the selected plastic tangent

- **Source** `SRC/material/nD/ASDPlasticMaterial3D/ASDPlasticMaterial3D.h:1241–1247,1363–1374`.
- **Effect** The elastic branch sets the elastic tangent. The plastic branch returns before reaching the call to compute the selected tangent.
- **Strut** Retains the elastic tangent for Forward Euler. RK45 computes the selected continuum or secant tangent after plastic integration.
- **Tests** `strut_parity_geo_asd_plastic_forward_euler` and `strut_parity_geo_asd_plastic_drucker_prager` exercise the Forward Euler step histories.

## SmoothPSConcrete can continue softening far beyond the crushing strain

- **Source** `material/uniaxial/SmoothPSConcrete.cpp:1421–1449,1762–1817`.
- **Effect** When the discriminant for the Saenz curve's derivative is nonnegative, the material starts its constant-stress tail at 1000 times the peak strain. For `35 8 30000` with default peak strain `0.002`, softening continues through strain `-0.2` and the zero-tangent tail starts at `-2.0`.
- **Strut** Reproduces the root selection and fallback limit.
- **Tests** `test_smooth_ps_concrete_axial_cycles` passes the crushing strain and reaches the constant-stress tail.

## SmoothPSConcrete passes a larger transition threshold near zero strain

- **Source** `material/uniaxial/SmoothPSConcrete.cpp:145–204,1467–1489`.
- **Effect** The initial transition is selected within a strain range of ±0.0001. The upper threshold passed into the interpolation is 0.001, which can make it take the endpoint extension or backbone path.
- **Strut** Preserves the two thresholds and their separate uses.
- **Tests** `test_smooth_ps_concrete_axial_cycles` and `strut_parity_material_smooth_ps_concrete` exercise forward and reverse crossings of zero.

## pyMacro2D force recorders return a zero scalar

- **Source** `SRC/element/pyMacro/PY_Macro2D.cpp:437–470` tests an inverted `strcmp` condition and registers response ID 3, while its getter only sets a value for ID 1.
- **Effect** A `force` recorder writes its initialized scalar zero instead of the four resisting force components.
- **Strut** Keeps the four components in equilibrium and returns the pinned scalar for a force recorder.
- **Tests** `strut_parity_elem_py_macro_2d` compares both the scalar recorder and the independently assembled support reactions.

## pyMacro2D accepts unused degradation and iteration arguments

- **Source** `SRC/element/pyMacro/PY_Macro2D.cpp:48–65` and `:99–102` parse and store `S1`, `s1`, tolerance, and maximum iteration count. Its update at `:298–357` starts from committed state, uses an explicit hysteresis increment, and computes degradation after the force and tangent.
- **Effect** None of these four arguments changes the element's resisting force or tangent. Its current resisting force and tangent use the previous committed degradation.
- **Strut** Accepts the arguments and preserves the committed-degradation order.
- **Tests** `strut_parity_elem_py_macro_2d` exercises the force history over reversals and nonzero time increments.

### Missing element in getEleClassTags

The single-tag form in `SRC/tcl/commands.cpp::getEleClassTags` and `SRC/interpreter/OpenSeesOutputCommands.cpp::OPS_getEleClassTags` dereferences the element pointer without checking whether the tag exists. Strut reports an unknown element for that input. The domain-query tests cover existing tags and mixed element classes.

## Thermal elemental load data can expose uninitialized temperatures

- **Source** `SRC/domain/load/Beam2dThermalAction.cpp:43–65,137–146` and `SRC/domain/load/ShellThermalAction.cpp:35–49,71–126,146–155`.
- **Effect** Some direct-profile constructors leave applied temperatures uninitialized before the first load application. `getEleLoadData` immediately exposes those slots. The pinned 3.8.0 probes returned zero for the affected slots.
- **Strut** Reports zero applied temperatures initially and the latest applied temperatures thereafter.
- **Tests** `test_tcl_thermal_element_load_data` in `tests/unit/test_domain_queries.py`.

## DuctileFracture reduces the response at commit

- **Source** `material/uniaxial/DuctileFracture.cpp:294–329,354–447`.
- **Effect** The material advances the fracture index and deterioration during commit. The recorder at that step sees the newly reduced response. If the point fails, the wrapped trial strain still advances, but the wrapped material no longer commits or reverts. The reported stress is the current wrapped trial stress times `1e-8`, and the tangent is the wrapped initial tangent times `1e-8`.
- **Strut** Updates the public response at commit and preserves subsequent trial-only evaluation of the wrapped material.
- **Tests** `test_ductile_fracture_axial_cycles` and `strut_parity_material_ductile_fracture` cover both fracture and strain-limit failure.

## DuctileFracture leaves omitted fracture coefficients uninitialized

- **Source** `material/uniaxial/DuctileFracture.cpp:64–158`.
- **Effect** The factory does not set defaults for `-c_mono`, `-c_cycl`, and `-c_symm`. If it accepts an option list that omits these coefficients, it forwards indeterminate values to the material.
- **Strut** Uses zero for omitted coefficients. The fixtures specify all three coefficients.
- **Tests** The parity cases use fully specified coefficients.

## Continuum uniaxial wrapper updates the lateral strain guess before checking convergence

- **Source** `SRC/material/uniaxial/ContinuumUniaxial.cpp:178–214`.
- **Effect** The wrapper keeps the updated transverse strain estimate after the final Newton correction. Its stress and condensed tangent come from the nD trial state evaluated before that correction.
- **Strut** Keeps the final estimate for the next trial and returns the force and tangent from the same preceding nD evaluation for the supported J2 backends.
- **Tests** `strut_parity_material_continuum` and `test_tcl_continuum_uniaxial` in `tests/unit/test_continuum_uniaxial.py`.

## componentElement2d adds the axial fixed-end force into the cached basic force on reads

- **Source** `SRC/element/componentElement/ComponentElement2d.cpp:512–514` sets the trial axial force in `update()`. The resisting-force and tangent methods at `:568–570` and `:585–588` each add the axial fixed-end force into that same cached value.
- **Effect** With axial element loads, repeated force or tangent evaluations before the next update can accumulate the fixed-end force. A transverse-only element load leaves this term zero.
- **Strut** Supports transverse uniform and point element loads. Axial element loads are outside the supported component-beam load forms.
- **Tests** `strut_parity_elem_component_beam_nonlinear` measures axial response from nodal kinematics and reverses both flexural hinges.

## SNAP Bilinear uses the previous accepted strain for its tangent

- **Source** `material/uniaxial/snap/Bilinear.cpp:473–534`.
- **Effect** The returned tangent is the secant from the preceding accepted response to the trial response. At an unchanged strain the tangent becomes the unloading stiffness.
- **Strut** Preserves the trial secant for post-commit recorder output.
- **Tests** `strut_parity_material_snap_bilinear` records the material stiffness across yielding, capping, and reversal.

## SNAP Bilinear reversion moves the starting history back an extra commit

- **Source** `material/uniaxial/snap/Bilinear.cpp:270–315`.
- **Effect** Explicit reversion sets the visible trial state to the current commit and then replaces the starting committed state with its predecessor. The next trial begins from that predecessor.
- **Strut** Keeps the two accepted states and restores both positions as OpenSees does.
- **Tests** `test_snap_bilinear_axial_cycles` checks trial evaluations at different commit intervals.

## Kratzig and Mehanny damage can read undefined trial values

- **Source** `damage/Kratzig.cpp:62–195` and `damage/Mehanny.cpp:135–158,215–231`.
- **Effect** Kratzig copies branch-local variables that some branches never assign into its trial state. The pinned Tcl executable can take the value from unrelated live registers. Mehanny initialization clears committed history but leaves trial history untouched. Reading damage before any update can therefore depend on previous allocator contents.
- **Strut** Carries forward the corresponding committed value for each undefined Kratzig field and initializes Mehanny's trial history to zero.
- **Tests** `test_snap_bilinear_defined_damage_histories` covers both damage models using the deterministic histories. The Kratzig reference was collected from the pinned executable with GDB substituting committed fields only when the source leaves a trial field undefined.


## DisplacementControl can use an equilibrium residual as part of its reference load

- **Source** `analysis/integrator/DisplacementControl.cpp:518–528,309–352`.
- **Effect** OpenSees constructs the reference vector at a domain change by applying the current load factor plus one and assembling unbalance. It assumes the previous state was in equilibrium. A residual surviving a material commit can enter the reference vector and reverse its sign. The pinned Tcl DuctileFracture truss with a unit reference load reached a load factor of roughly `3.9e14` and drifted from its prescribed displacement.
- **Strut** Uses the incremental load vector and solves the displacement constraint directly.
- **Tests** `strut_parity_material_ductile_fracture` uses a reference load of 1000 at the control DOF. The fixture keeps both fracture events and all 272 prescribed steps.

## DisplacementControl rounds domain time when it builds the reference load

- **Source** `analysis/integrator/DisplacementControl.cpp:514–524`.
- **Effect** The integrator adds one to domain time to form the reference load, then subtracts one and writes the result back. This can round a small nonzero load factor whenever the script recreates the integrator.
- **Strut** Native planar force-beam displacement control follows the same arithmetic when it rebuilds the reference load.
- **Affected cases** `opensees_example_ex5_frame2d_analyze_static_cycle` and `opensees_example_ex6_genericframe2d_analyze_static_cycle`.

## DisplacementControl can use a near-zero UniformExcitation reference

- **Source** `analysis/integrator/DisplacementControl.cpp:227–253,514–538`, `domain/pattern/EarthquakePattern.cpp:73–104`, and `domain/pattern/TrigSeries.cpp:156–171`.
- **Effect** The sine series in the upstream HystereticPoly example gives a tiny floating-point acceleration at the integrator's initial reference time of 1. The solve accepts that nonzero direction and advances pseudo-time outside the excitation interval. Pinned Tcl reaches approximately `5.89e15` after 100 steps.
- **Strut** Evaluates the excitation at the same domain time plus one when forming the reference and evaluates the actual excitation at each trial time.
- **Tests** `opensees_source_hysteretic_poly` compares all 500 recorded displacement, reaction, stress, strain, and tangent samples.

## ASDPlasticMaterial3D Forward Euler aliases the plastic flow direction during correction

- **Source** `SRC/material/nD/ASDPlasticMaterial3D/ASDPlasticMaterial3D.h:1327–1339` and the static return buffers in `PlasticFlowDirections/DruckerPrager_PF.h:50–87` and `PlasticFlowDirections/VonMises_PF.h:50–69`.
- **Effect** Forward Euler passes the original flow-direction reference to the hardening calculation. The intervening corrected-flow call overwrites the shared buffer, so that reference contains the corrected direction.
- **Strut** Uses the corrected flow direction for the correction hardening term.
- **Tests** `strut_parity_geo_asd_plastic_drucker_prager` detects the difference after load reversal.

## forceBeamColumnCSBDI omits the constant term of the shear influence derivative

- **Source** `SRC/element/forceBeamColumn/ForceBeamColumnCBDI2d.cpp:2168–2175`.
- **Effect** Integer division in `getHgp` drops the constant part of each nonconstant shear basis function. This changes the shear slope used by the element when axial force acts.
- **Strut** Uses the upstream shear influence derivative in section equilibrium and its consistent tangent.
- **Tests** `strut_parity_elem_force_beam_csbdi` and `test_python_csbdi_section_response`.

## Tcl forceBeamColumnCSBDI omits parsed iteration options

- **Source** `SRC/element/forceBeamColumn/TclForceBeamColumnCommand.cpp:497–500,1507–1510` and `SRC/runtime/commands/modeling/element/frames.cpp:223–229`.
- **Effect** The Tcl constructors pass the shear flag and density while relying on the default 10 iterations and tolerance of 1e-12. The OpenSeesPy factory passes the parsed values.
- **Strut** Keeps the defaults for Tcl and forwards the explicit options in Python.
- **Tests** `strut_parity_elem_force_beam_csbdi` uses the default settings. `test_python_csbdi_section_response` passes explicit settings.

## Dodd_Restrepo can retain stress and tangent after exceeding the peak strain

- **Source** `material/uniaxial/DoddRestrepo.f:195–200,413–414` and `material/uniaxial/Dodd_Restrepo.cpp:207–238`.
- **Effect** The fracture branch clears natural stress and ultimate stress and returns before writing the engineering stress and tangent. The wrapper reads the retained outputs. If the first trial exceeds the limit, those output fields have never been assigned. Pinned Tcl reports zeros for that case with ordinary allocation and values near `-3.72e-103` with `MALLOC_PERTURB_=85`.
- **Strut** Retains the previous evaluated output and initializes the two undefined engineering outputs to zero.
- **Tests** `test_dodd_restrepo_axial_cycles` includes post-limit trials. `test_dodd_restrepo_virgin_fracture` covers the deterministic first-trial initialization.

## Dodd_Restrepo limits the Bauschinger slope by modifying its argument

- **Source** `material/uniaxial/DoddRestrepo.f:327–339,396–402,487–488`.
- **Effect** The Bauschinger routine replaces its final slope argument when the chord-derived bound is lower. Major branches pass the material's ultimate stress or yield stress as that argument. The change can affect later trials even without a commit.
- **Strut** Preserves the modified value at the same call sites.
- **Tests** `test_dodd_restrepo_axial_cycles` exercises major and minor reversals with two commit intervals. `strut_parity_material_dodd_restrepo` records the accepted cyclic response.

## DoddRestr retains the last evaluated tangent after fatigue rupture

- **Source** `material/uniaxial/STEELDR.f:140–144,740–758,770–772` and `material/uniaxial/DoddRestr.cpp:395–404`.
- **Effect** When accumulated fatigue first crosses the limit, the routine clears the stress and writes the tangent using that zero stress. Later calls return zero stress without writing tangent or advancing the material history. The C++ wrapper keeps the tangent returned by the last evaluation, even when that evaluation has not been committed.
- **Strut** Preserves the cached tangent and the ruptured history on subsequent trials.
- **Tests** `test_dodd_restr_axial_cycles` tests the three optional fatigue coefficients with two commit intervals. `strut_parity_material_dodd_restr` records stress and tangent through and after rupture.

## CloughHenry hides nonnegative force and tangent

- **Source** `material/uniaxial/snap/CloughHenry.cpp:195–213,270–628`.
- **Effect** Trial and committed history retain both force directions. The public stress and tangent are both zero whenever the trial force is nonnegative. The initial tangent getter still returns the input modulus.
- **Strut** Applies that projection to the public response while carrying both force directions in history.
- **Tests** `test_snap_cyclic_axial_cycles` and `strut_parity_material_snap_cyclic` cycle through tension and compression.

## SNAP cyclic reversion can roll the starting history back an extra commit

- **Source** `material/uniaxial/snap/CloughDamage.cpp:218–229`, `Pinching.cpp:205–212`, and `PinchingDamage.cpp:231–242`.
- **Effect** Reversion returns the latest accepted response but sets the starting committed material history to the preceding commit. Clough and CloughHenry instead restore the latest accepted state without rolling back the starting history.
- **Strut** Keeps the latest two accepted states for the three rolling variants and uses the source's reversion for each family.
- **Tests** `test_snap_cyclic_axial_cycles` checks both accepted and intermediate trials.

## CloughDamage can dereference an absent strength damage model

- **Source** `material/uniaxial/snap/CloughDamage.cpp:552–572`.
- **Effect** The first general damage read checks the stiffness pointer and dereferences the strength pointer. The stiffness value read here does not affect the response. When the stiffness slot is set and the strength slot is empty the pinned material can crash.
- **Strut** Makes the redundant read when the referenced model exists. Uses zero when that slot is empty.
- **Tests** `strut_parity_material_snap_cyclic` exercises separate strength and stiffness damage models.

## Fractional SNAP energy degradation can leave Pinching trial outputs undefined

- **Source** `material/uniaxial/snap/Pinching.cpp:394–439,497–540,575–585`, `PinchingDamage.cpp:420–465,525–568`, and `damage/HystereticEnergy.cpp:128–165`.
- **Effect** Negative work divided by the remaining capacity can produce a negative input to a fractional power. In the Pinching reloading law, if the resulting pinch displacement is NaN then neither comparison selects a branch. The outgoing force and tangent can contain prior stack values.
- **Strut** Preserves floating-point NaNs and supplies NaN for a reloading branch with undefined outputs.
- **Tests** The fully committed fractional-power histories and the partially committed integer-power histories in `test_snap_cyclic_axial_cycles` use deterministic parameter combinations.

## YieldSurfaceSection2d adds plastic stiffness through a six-row loop

- **Source** `SRC/material/section/yieldSurface/YieldSurfaceSection2d.cpp:152–164` passes a 2×2 matrix to `SRC/material/yieldSurface/yieldSurfaceBC/YieldSurface_BC2D.cpp:411–426`.
- **Effect** The yield-surface helper visits six diagonal positions even though the section owns only two. The pinned binary produced stable in-range axial and flexural responses on the tested Orbison paths.
- **Strut** Applies the plastic stiffness to the two valid axial and flexural entries.
- **Tests** `test_orbison_section_under_combined_reversals` and `strut_parity_geo_ys_section_orbison`.

## YS_Section2D02 does not degrade with null evolution

- **Source** `SRC/material/section/yieldSurface/YS_Section2D02.cpp:48–62` reads the evolution model's trial plastic strain. `SRC/material/yieldSurface/evolution/NullEvolution.cpp:95–103` always returns zero.
- **Effect** A fixed surface permits yielding and reversal but reports zero rotational plastic strain to the degradation rule. Isotropic evolution computes plastic strain and activates degradation.
- **Strut** Uses the same evolution-specific plastic rotation, keeping the elastic bending factor unchanged for null evolution.
- **Tests** `test_orbison_section_under_combined_reversals` compares null and isotropic evolution paths. `strut_parity_geo_ys_section_orbison` exercises stiffness degradation in a zero-length hinge.

## SoilFootingSection2d returns zero initial tangent and flexibility

- **Source** `SRC/material/section/yieldSurface/SoilFootingSection2d.cpp:2029–2055`.
- **Effect** Both methods return zero-filled matrices. The first current tangent instead has the vertical, horizontal and rotational elastic stiffnesses.
- **Strut** Preserves the distinction between initial and current tangent. The direct section tester also reports zero for the footing's flexibility response.
- **Tests** `test_soil_footing_settlement_rocking_and_shear` checks the current tangent and `strut_parity_geo_soil_footing` uses Newton's current tangent.

## SoilFootingSection2d applies vertical capacity limits only in the coupled branch

- **Source** `SRC/material/section/yieldSurface/SoilFootingSection2d.cpp`, the `switch1 == 4` branch and coupled `dVt` limits in `applyLoading`.
- **Effect** When the previous tangent predicts only a vertical load increment, the method returns before applying the normal-force limits. The coupled branch uses a 1% capacity floor in tension and 99% capacity when overshooting compression capacity. The vertical branch can also discard rotation or shear increments if their previous tangent is zero.
- **Strut** Uses the same trial-force branch selection and capacity limits.
- **Tests** `test_soil_footing_settlement_rocking_and_shear` includes uplift to the tension floor, a zero-tangent reversal, and vertical loading above capacity.

## ASDPlasticMaterial3D modified Euler resets substep hardening to the global commit

- **Source** `material/nD/ASDPlasticMaterial3D/ASDPlasticMaterial3D.h:2830–2876,2981–3022,3511–3555`.
- **Effect** Modified Euler adds each substep's internal variable increments to the most recently committed global-step state. Its stress and plastic strain instead accumulate across substeps. Iterative return with modified Euler freezes these variables while bracketing the yield surface. Iterative return with RK45 tests them at each candidate multiplier.
- **Strut** Uses the same constitutive state for each of these evaluations.
- **Tests** `strut_parity_geo_asd_plastic_modified_euler`, `strut_parity_geo_asd_plastic_modified_euler_substeps`, and `strut_parity_geo_asd_plastic_iterative_return`.

## componentElement2d uses lumped inertia even with consistent mass

- **Source** `SRC/element/componentElement/ComponentElement2d.cpp:626–660` returns a consistent matrix under `-cMass`. Its excitation and inertia-inclusive force methods at `:742–798` always apply translational lumped mass.
- **Effect** The tangent, Rayleigh damping, and eigenanalysis see the consistent matrix. The transient residual acceleration term and uniform-excitation load use the lumped matrix. With free rotations, this can cause Newton convergence failure even with elastic hinges.
- **Strut** Uses consistent mass in the tangent, damping, and eigenanalysis, and applies a residual-only mass correction. The component beam supports this path in the nonlinear transient driver.
- **Tests** `strut_parity_elem_component_beam_consistent_mass` compares the displacement and force history with the pinned lumped-residual behavior.

## Corotational2d uses inconsistent entries when applying rigid offsets to its tangent

- **Source** `SRC/coordTransformation/CorotCrdTransf2d.cpp:698–733` and `:882–917` substitute the translational cross entry for the second transverse diagonal and apply the J offset to one term that would ordinarily use the I offset.
- **Effect** With nonzero offsets, the tangent can differ from the derivative of the resisting force. The pinned model can take additional Newton iterations even when its hinges are elastic.
- **Strut** Applies the pinned rotational-entry substitutions to the component beam tangent while using the ordinary rigid-offset force projection.
- **Tests** `strut_parity_elem_component_beam_corot_offsets` exercises unequal end offsets under nonlinear displacements and reversal.

## elastomericBearingBoucWenMod overwrites the same temperature coefficient four times

- **Source** `SRC/element/elastomericBearing/ElastomericBearingBoucWenMod3d.cpp:141–151` reads four values for `-TMod` and assigns all four to `b1`. The remaining coefficients retain their initialized zero values.
- **Effect** The last value directly scales the bearing's shear response. The three preceding values make no contribution.
- **Strut** Uses the fourth coefficient as the multiplier.
- **Tests** `strut_parity_elem_bouc_wen_mod_bearing` uses distinct values for all four entries and checks basic force and hysteretic state.

## elastomericBearingBoucWenMod uses an unguarded logarithm of axial pressure

- **Source** `SRC/element/elastomericBearing/ElastomericBearingBoucWenMod3d.cpp:474–480` evaluates `a1*log(abs(N/Ac))+a2` even when axial pressure and `a1` are zero.
- **Effect** A nonzero shear increment at zero axial force can produce nonfinite forces, including with default pressure coefficients.
- **Strut** Applies the same pressure law. The parity case first applies axial compression.
- **Tests** `strut_parity_elem_bouc_wen_mod_bearing` varies axial load during the shear reversal.

## elastomericBearingBoucWenMod uses a shortened decimal pi

- **Source** `SRC/element/elastomericBearing/ElastomericBearingBoucWenMod3d.cpp:38`, `:251–264`, and `:474` use 3.14159 for loaded area and section inertia.
- **Effect** Pressure-sensitive shear and axial and rotational stiffness differ slightly from a calculation using full-precision pi.
- **Strut** Uses 3.14159 in the same expressions.
- **Tests** `strut_parity_elem_bouc_wen_mod_bearing` compares the axial displacement, lateral force, and hysteretic state histories.

## element2dGNL does not register its legacy element recorder responses

- **Source** `SRC/element/updatedLagrangianBeamColumn/UpdatedLagrangianBeam2D.h:99` declares the two-argument `setResponse` method implemented at `UpdatedLagrangianBeam2D.cpp:824–873`. Generic element recorders invoke the three-argument `Element::setResponse` overload instead.
- **Effect** The registered beam provides six global forces through `eleForce`. OpenSeesPy 3.8.0 returns an empty `eleResponse` result for the stale recorder names.
- **Strut** Uses the registered behavior and retains the six-component force query.
- **Tests** `strut_parity_elem_updated_lagrangian_beam` records nodal displacements and reactions for the first-order and updated-Lagrangian modes.

## SteelDRC keeps the uncommitted negative unloading stress on rollback

`SteelDRC::commitState()` and `SteelDRC::revertToLastCommit()` in
`SRC/material/uniaxial/SteelDRC.cpp:375` and `:434` each copy the
positive unloading stress twice, leaving the negative unloading stress
uncopied. A negative-direction reversal during one trial can therefore
affect a subsequent trial even when the first trial was never committed.
Strut retains this trial slot through rollback. The three-trial commit
schedule in `test_steel_drc_tester.py` exercises it.

## SteelDRC computes secant stiffness across mixed strain coordinates

`SteelDRC::getTangent()` in `SRC/material/uniaxial/SteelDRC.cpp:349`
subtracts the natural-coordinate reversal strain and stress from the current
engineering strain and stress for `-stiffOutput 1`. Strut preserves the
coordinate mix and applies the same tangent bounds. Both the standalone
tester and `material_steel_drc.tcl` exercise this mode.

## ASDPlasticMaterial3D Mohr–Coulomb uses two different stress directions

- **Source** `material/nD/ASDPlasticMaterial3D/YieldFunctions/MohrCoulomb_YF.h:52–174`, `PlasticFlowDirections/MohrCoulomb_PF.h:75–185`, and `OTHER/eigenAPI/typedefs.h:483–501`.
- **Effect** The analytical third invariant vector's final two shear entries repeat factors from other components. The finite-difference flow also converts cohesion from degrees to radians in the potential's constant term, although this scaling cancels mathematically in the differentiation. After computing its direction with the friction angle, the flow replaces its isotropic component with the sine of the dilatancy angle.
- **Strut** Preserves the component formulas and the finite-difference and dilatancy calculations.
- **Tests** `strut_parity_geo_asd_plastic_mohr_coulomb_analytical`, `strut_parity_geo_asd_plastic_mohr_coulomb_numerical`, and `strut_parity_geo_asd_plastic_mohr_coulomb_von_mises`.

## ASDPlasticMaterial3D initializes distinct backstresses through one name

- **Source** `material/nD/ASDPlasticMaterial3D/utuple_storage.h:352–374`, `ASD_material_definitions.cpp:3–362`, and `ASDPlasticMaterial3D.h:1303–1313,3116–3198`.
- **Effect** A DSL combination can declare two `BackStress` variables with different hardening functions. The name-based initializer sets every matching tuple slot. Yield and flow subsequently read their own slots, and both states evolve under the same plastic multiplier.
- **Strut** Copies the initial vector to each typed slot and gives each an independent evolution history. A repeated policy uses one shared slot.
- **Tests** `strut_parity_geo_asd_plastic_linear_af_rk45`, `strut_parity_geo_asd_plastic_af_null_forward`, `strut_parity_geo_asd_plastic_null_af_modified`, and `strut_parity_geo_asd_plastic_linear_null_mohr_flow`.

## FRPConfinedConcrete02 usage strings swap modulus and peak strain

The input error messages in `OPS_FRPConfinedConcrete02()`
(`SRC/material/uniaxial/FRPConfinedConcrete02.cpp:55` onward) show
`fc0 ec0 Ec`. The factory forwards the arguments unchanged to constructors
that consume `fc0 Ec ec0`. Strut consumes the actual order for the
unconfined, `-Ultimate` and `-JacketC` forms and shows that order in its
validation message. Both FRPConfinedConcrete02 parity cases use all three
forms.

## FRPConfinedConcrete02 updates rollback history during trial evaluation

`FRPConfinedConcrete02::setTrialStrain()` and `::GetRefPoint()`
(`SRC/material/uniaxial/FRPConfinedConcrete02.cpp:307` and `:1105`)
normally retain the last committed strain as their baseline, yet mutate
trial loading direction and the stored reference point before committing.
Crushing also overwrites the saved strain and stress before commit.
Strut preserves these mutations and restores the same fields on
`revertToLastCommit`. The three-trial commit schedule in
`test_frp_confined_concrete02_tester.py` covers the uncommitted transitions.

### Masonry panel responses and 3D plane selection

- `SRC/element/masonry/MasonPan3D.cpp`, `setDomain`, computes the first coordinate difference as `x7 - x7`. The branch selects X-Z when the node-1-to-node-7 Y difference is zero, then X-Y when the Z difference is zero, and Y-Z otherwise. Strut follows that order and uses the selected plane even for an oblique panel. `strut_parity_elem_masonry_panel_3d` exercises each of the three branches.
- `SRC/element/masonry/MasonPan3D.cpp`, `setResponse`, initializes global force responses with 36 entries although `getResponse` returns a 72-entry vector. Pinned Tcl 3.8.0 returns all 72 entries for an explicit force query, but crashes when an Element recorder requests the same vector. Strut supports explicit force queries and omits that unsupported recorder. The 3D parity case checks global forces through fixed-node reactions.
- The 3D `basicStiffness` response in `MasonPan3D::getResponse` indexes 72 materials even though the element has six. The 2D `material` path in `MasonPan12::setResponse` dereferences its unset auxiliary material after selecting a diagonal. Strut returns an empty response for these unsafe paths. The 2D parity case checks its supported six-by-six basic stiffness, and the 3D case checks three supported individual material responses.

## DRAIN Hardening02 reports zero initial stiffness

- **Source** `material/uniaxial/DrainMaterial.cpp:74–91,212–229` and `drain/DrainHardeningMaterial.cpp:34–43`. The base constructor calls the Fortran routine while the four material properties are still zero. Copy construction repeats the same sequence.
- **Effect** The initial tangent is zero, while prescribing zero strain returns the elastic modulus. At exact yield, or when repeating a committed strain, the DRAIN return map can return the elastic tangent.
- **Strut** Preserves the zero initial tangent and applies the DRAIN trial update even at unchanged strain. Its separate back stress follows the Fortran update order.
- **Parity case** `strut_parity_material_drain_hardening`.

## Tcl dispBeamColumnNL selects ForceBeamColumn3d in spatial models

- **Source** `element/forceBeamColumn/TclForceBeamColumnCommand.cpp:518–527,1519–1528` and `interpreter/OpenSeesElementCommands.cpp:431–440`.
- **Effect** Pinned Tcl accepts `element dispBeamColumnNL` in a spatial model but constructs class 74, ForceBeamColumn3d. Pinned OpenSeesPy constructs class 640, DispBeamColumnNL3d.
- **Strut** Routes the Tcl command to the generic force element in spatial models.
- **Tests** `strut_parity_elem_disp_beam_column_nl_spatial_tcl`.

### Displacement-based beam section sensitivity

- The dedicated `dispBeamColumnWithSensitivity` factory interprets `section N` as a section **tag** in `DispBeamColumn2dWithSensitivity::setParameter` and `DispBeamColumn3dWithSensitivity::setParameter`. Every matching integration point receives the parameter. Pinned 3.8.0 accepts a parameter with an unmatched tag and returns zero displacement sensitivity. Strut preserves that behavior in `disp_beam_column_with_sensitivity`.
- The source checkout's `DispBeamColumn3dWithSensitivity::getResistingForceSensitivity` shows the torsion contribution commented out. Both pinned 3.8.0 frontends produce nonzero displacement gradients for the elastic torsion parameters `G` and `J`. Strut integrates the torsional derivative as verified by the rotated spatial cantilever in `disp_beam_column_with_sensitivity`.

### Embedded beam contact friction and integration direction

- `SRC/element/UWelements/QuadBeamEmbedContact.cpp`, `update`, returns the Coulomb limit in the direction of the last committed shear instead of the trial shear. The first increment beyond the limit can therefore produce zero shear when the committed value is zero. Strut uses the same sign rule in `strut_parity_elem_quad_beam_embed_contact`.
- `QuadBeamEmbedContact::getIntJacobian` orders the crossing points by the quad edge traversal and then uses both beam tangents in their original direction. The resulting Jacobian depends on that crossing order. Strut preserves the traversal and derivative formula, including the reversed crossing in the parity case.

## DowelType integrates the cubic backbone beyond its parameter interval

The Bezier constructor in `SRC/material/uniaxial/DowelType.cpp:336–365`
advances the integration parameter by `0.1` for 20 segments. It includes
the extrapolated cubic between `t=1` and `t=2` when computing the
monotonic energy used by the cyclic damage law. Strut uses the same grid.
The Bezier variants in both DowelType parity fixtures exercise this
energy term.

## DowelType indexes before the piecewise table at its left endpoint

The piecewise tangent lookup in `SRC/material/uniaxial/DowelType.cpp:551–563`
starts at index zero and reads index minus one at the lowest displacement.
Strut takes the slope of the adjacent in-range segment at this boundary.
Both DowelType parity fixtures compare piecewise unloading, reloading and
responses near interior breakpoints.

## Masonry and Masonryt change the committed area during a trial

The trial methods in `SRC/material/uniaxial/Masonry.cpp:169–248` and
`SRC/material/uniaxial/Masonryt.cpp:161–243` assign the degrading effective
area to the committed area field before commit. Reaching the reduced area
therefore persists even if the trial is rolled back. Strut keeps the
area outside its reverted response state. Both Masonry parity fixtures
include area degradation.

## Masonryt accumulates tensile history over repeated trial strains

`Masonryt::setTrialStrain()` and `Masonryt::TRACCION()` in
`SRC/material/uniaxial/Masonryt.cpp:161` and `:717` retain the tensile peak
and start indicator between trials. A repeated displacement can therefore
change the tangent before commit. The tension law also shadows its local
softening strain cap in the positive-strain branch, leaving the uncapped
plastic strain there. Strut retains the trial fields and follows the same
branch calculations. The Masonryt truss and three-trial tester cases
exercise this behavior.

## Masonry unloading uses a tangent difference in the fourth rule

In the fourth stress-tangent rule, both masonry materials estimate a
replacement end tangent by dividing a stress difference by the difference
of the endpoint tangents. Other branches use the strain difference.
The expressions appear in `SRC/material/uniaxial/Masonry.cpp:1076` and
`SRC/material/uniaxial/Masonryt.cpp:1219`. Strut follows the fourth rule's
expression when its end tangent is nonpositive. The Masonry cyclic histories
exercise reloading from the fourth rule.

## SLModel does not use its diameter-to-thickness ratio in the response

The factory in `SRC/material/uniaxial/SLModel.cpp:17–59` accepts `Dt` and
`revertToStart()` computes `Dteq` from it at line 694. The stress, stiffness
and energy-degradation calculations never read either value. Strut stores
the original argument for serialization and follows the same response law.
The SLModel material tester compares the cyclic response.

## SLModel changes its residual stress after committing failure

`SLModel::setTrialStrain()` in `SRC/material/uniaxial/SLModel.cpp:262` and `:335`
reports a stress of `-0.0001` at the trial that first reaches its terminal
compressive strain. After committing that state, a different trial strain
reports `-0.00001` with the same `1e-10` tangent. Strut preserves the
transition. The third material in the SLModel standalone and truss cases
reaches this state.

## OOHysteretic can use an uninitialized Pincheira ductility

`PincheiraStiffnessDegradation::revertToStart()` and
`::revertToLastCommit()` in
`SRC/material/uniaxial/stiffness/PincheiraStiffnessDegradation.cpp:168` and
`:158` do not initialize the trial ductility used by `getValue()`.
OOHysteretic asks for the current value before setting the first trial
measure when it updates a reversal, so an arbitrary initial ductility can
pollute the historical maximum and change reloading. Strut initializes
the trial ductility to zero and preserves its later update and rollback
semantics. The OOHysteretic fixtures exercise Pincheira with stable pinned
reference histories.

## OOHysteretic reuses the prior measure for section-oriented degradation

`OOHystereticMaterial::getVariable()` in
`SRC/material/uniaxial/OOHystereticMaterial.cpp:1010` leaves the passed
information object untouched for a measure it cannot resolve. The
reversal routines reuse that object across unloading, stiffness, and
strength, so ACI or Petrangeli can consume the previous rule's measure.
Strut reproduces the order and initializes the first unresolved measure to
zero. Both cyclic fixtures include ACI and Petrangeli with a resolved
ductility measure before the strength rule.

## Binary recorder conversion counts the last byte twice

- **Source** `handler/BinaryFileStream.cpp:640–672`. The width inference counts the failed read after EOF and uses the last byte again when detecting line separators.
- **Effect** A single row of four doubles can be read as two rows of two. An empty binary recorder converts to one newline. Output text uses the default C++ stream precision of six significant digits.
- **Strut** Uses the pinned inferred width and row count, including the repeated last-byte check. Its text reader sizes numeric tokens dynamically.
- **Tests** `test_recorder_file_conversions` checks the converted bytes and text in Tcl and Python.

## Negative lognormal variables return a decreasing cumulative probability

- **Source** `reliability/domain/distributions/LognormalRV.cpp`, `getCDFvalue`.
- **Effect** The negative branch complements the probability twice for negative inputs and returns zero for nonnegative inputs. The inverse CDF uses a single complement.
- **Strut** Reproduces the observed CDF and inverse CDF independently.
- **Tests** `test_random_variable_statistics` exercises both ways of constructing a negative lognormal variable.

### Vertically gated zero-length spring reclosure

`SRC/element/zeroLength/ZeroLengthVG_HG.cpp`, `update`, sets the horizontal trial displacement at node j to zero when the committed vertical gap was open and the current trial closes. This happens on each trial of the closing step and can prevent Newton convergence with simultaneous horizontal loading. Strut applies the reset inside the spring evaluation. The pinned history in `strut_parity_elem_vertical_gate_zero_length` unloads the horizontal demand around reclosure. The effect on other elements attached to node j remains unimplemented.

## ElasticForceBeamColumnWarping2d force responses differ in width

- **Source** `element/forceBeamColumn/ElasticForceBeamColumnWarping2d.cpp:90,1279–1292,1426–1486`.
- **Effect** The force recorder is initialized with a ten-entry vector. The transformation returns eight nodal force components. Pinned recorders preserve two trailing zeros, while `eleForce` and `eleResponse force` return eight entries.
- **Strut** Supplies eight direct force values and ten recorder columns.
- **Tests** `strut_parity_elem_elastic_force_beam_warping`.

## ASDConcrete1D returns the implicit stress with the trial tangent

`ASDConcrete1DMaterial::commitState()` in
`SRC/material/uniaxial/ASDConcrete1DMaterial.cpp:1094` recomputes the
stress with the implicit algorithm for an IMPL-EX material while leaving
the trial tangent in place. `revertToLastCommit()` also leaves the tangent
untouched. Strut preserves the independently updated stress and tangent.
The IMPL-EX variant in both ASDConcrete1D parity fixtures exercises the
commit response.

## ForceBeamColumnWarping2d recorder sizes

- **Source** `element/forceBeamColumn/ForceBeamColumnWarping2d.cpp`, `setResponse` and `getResponse`.
- **Effect** The global recorder retains two trailing zeros beyond the eight nodal forces, as with the elastic class. The basic-force response initializes the recorder with a three-entry vector but returns five basic forces. The pinned Tcl process aborts with heap corruption when recording that response in the tested cantilever.
- **Strut** Uses eight direct global force values, ten global recorder columns and five basic force values.
- **Tests** `strut_parity_elem_force_beam_warping_elastic_section` covers global and section output and basic deformation through reversal. The basic-force recorder was probed separately.

### FPBearingPTV samples friction once per time step

- Source `SRC/element/frictionBearing/FPBearingPTV.cpp`, `FPBearingPTV::update`, the branch starting with `if (tCurrent > DomainTime(iCountTime-1))`.
- The first update at a new domain time determines the pressure, velocity and temperature factors for all further iterations at that time. The final friction force uses the current normal force, so the pressure factor can reflect the previous time step's axial equilibrium state.
- Strut preserves the time latch and evaluates the restoring force with current compression. The `strut_parity_elem_fp_bearing_ptv` history checks the three factors, friction, heat flux, temperature and global force under increasing compression and reversed slip.

### ASDSteel1D leaves the controlled uniaxial trial return value uninitialized

The no-buckling, no-slip branch in `SRC/material/uniaxial/ASDSteel1DMaterial.cpp:2204–2263`
declares a second `retval` inside the IMPL-EX error-control branch.
The outer return value remains uninitialized even when both constitutive updates
finish. Strut uses the computed error and time-step threshold to signal a request
for step reduction. The direct ASDSteel1D tester reads responses and does not
observe the status value.

### LimitState crashes when constructed without a limit curve

The curve-less constructors in `SRC/material/uniaxial/limitState/LimitStateMaterial.cpp`
leave `theCurve` null and call `revertToStart()`, which unconditionally dereferences it
at line 892. OpenSees 3.8.0 Tcl exits with a segmentation fault on the curve-less input.
Strut requires a curve for its supported LimitState form. The curve-driven cyclic fixture
`material_limit_state.tcl` uses a ThreePoint curve.

### LimitState computes negative envelope energy with multiplied trapezoids

The curve-aware constructor and `getNewBackbone()` in
`SRC/material/uniaxial/limitState/LimitStateMaterial.cpp:391–392,1329–1330` multiply
the final two negative-backbone trapezoids in the energy denominator for cyclic
damage. Strut preserves the product and recalculates the denominator before copying
the failed backbone to the opposite direction. The nonzero energy damage in
`material_limit_state.tcl` exercises this behavior.

## AllIndependent uses the lognormal scale sign when transforming samples

- **Source** `reliability/analysis/transformation/AllIndependentTransformation.cpp`, `z_to_x`, selects the negative lognormal branch using the sign of zeta.
- **Effect** Defining a lognormal variable with negative mean and positive standard deviation produces positive transformed values even when its inverse CDF returns negative values.
- **Strut** Uses the same scale-sign check for independent transformations.
- **Tests** `test_independent_probability_transformation` checks the default ordering and an explicit permutation of the variable tags.

### Explicit-time Path factory ignores `-useLast`

- Source `SRC/domain/pattern/PathSeries.cpp`, `OPS_PathSeries`. The explicit-time constructors for `-time/-values` and `-fileTime/-filePath` receive the factor and omit the parsed `useLast` flag. The `-dt` constructor receives the flag.
- Pinned Tcl and OpenSeesPy 3.8.0 both return the last explicit-time sample at its exact timestamp and zero after it, even with `-useLast`. The Tcl inline `Path` within a pattern exhibits the same endpoint behavior.
- Strut follows these rules at the OpenSees command frontends. The `strut_parity_path_use_last_endpoint` case compares tagged list and file inputs, the Tcl inline form, and a constant-interval control. The `strut_parity_elem_vertical_gate_zero_length` case also reaches the explicit Path endpoint.

### TFPbearing treats the two directions differently during displacement substeps

- Sources `SRC/element/frictionBearing/TFP_Bearing.cpp` and `TFP_Bearing2d.cpp`, methods `update` and `kt3Drma`.
- The two versions both split a sharp change of interface tangent into 0.0001-unit increments. During those increments, the second lateral direction retains its full-step predicted interface displacement while the first direction advances by substep. On an unsubdivided step, the plastic displacement response uses the first, committed-state return map. The spatial version also adds four asymmetric curvature couplings before condensation, while the planar version modifies four radii instead.
- Strut preserves the substep asymmetry, plastic history timing and dimension-specific tangent. Tests `strut_parity_elem_tfp_bearing_planar` and `strut_parity_elem_tfp_bearing_spatial` exercise spring yield and reversal under varying compression.
- The 26-argument factory branch overwrites the supplied yield displacement and leaves the vertical stiffness slot uninitialized. Strut requires the complete pair when yield displacement is supplied.

## Legacy planar PFEM pressure node selection

- **Source** `element/PFEMElement/PFEMElement2D.cpp`, `setDomain`, and `domain/constraints/Pressure_Constraint.cpp`, the two-integer constructor.
- **Effect** The fluid element passes the integer 1 intending to create a one-DOF pressure node. The pinned constraint interprets it as an existing node tag. Several Fluid elements can share pressure node 1, and constraints remain available after the Fluid element is removed. The legacy Tcl Bubble factory spelling is `PFEMElement2DBuble`.
- **Strut** Preserves this pressure node mapping in the supported Tcl model. The Python factories use explicit pressure constraints.
- **Tests** `strut_parity_elem_pfem_triangle_fluid`, `strut_parity_elem_pfem_triangle_bubble`, and `strut_parity_elem_pfem_triangle_mini`.

## Planar MINI pressure stabilization is tangent-only

- **Source** `element/PFEMElement/PFEMElement2Dmini.cpp`, `getDamp` and `getResistingForceIncInertia`.
- **Effect** The Laplace pressure stabilization is included in the tangent and omitted from the residual. Shared pressure degrees of freedom can give a singular system, and nonzero pressure excitation can produce divergent Newton iterations even when a pressure gauge is fixed.
- **Strut** Retains the tangent-only term. The pinned trace uses the common pressure node as a fixed gauge.
- **Tests** `strut_parity_elem_pfem_triangle_mini` checks the corner and explicit bubble velocities.

## ForceBeamColumn3dThermal updates the section temperatures when reactions are queried

- **Source** `element/forceBeamColumn/ForceBeamColumn3dThermal.cpp`, `addLoad`, `getResistingForce`, `computeReactions`, and `update`.
- **Effect** The element updates the section temperature from `computeReactions` during force evaluation. In a thermal-only cantilever with one free rotation, a temperature change can reach the force evaluation after the final displacement update, so the recorded response can lag one step.
- **Strut** Includes the applied temperature in the section compatibility update. The OpenSees lag on a step with zero displacement correction is currently unimplemented.
- **Tests** `strut_parity_elem_force_beam_thermal_gradient_cycle_3d` records the spatial thermal fiber beam during heating and cooling with a simultaneous varying nodal moment. The lag was observed in a separate thermal-only probe.

### GMG_CyclicReinforcedConcrete can retain its last force beyond an ultimate displacement

The state tests in `SRC/material/uniaxial/GMG_CyclicReinforcedConcrete.cpp:2111–2186`
can return 999 after the displacement exceeds a damaged ultimate limit. The
corresponding switch in `setTrialStrain()` has no default action, so the force
and tangent can retain their prior values even on a subsequent reversal.
Strut preserves the state tests and the retained response. The committed
GMG cyclic tester fixture exercises this behavior.

### PinchingLimitState can fall back to the elastic line during a large cyclic jump

In `SRC/material/uniaxial/limitState/PinchingLimitStateMaterial.cpp:996–1039`,
`getStateFlag()` can return 999 when a step crosses multiple hysteresis branches.
The default trial path at lines 460–462 returns the elastic response, and commit
retains the fallback state. Strut preserves this transition. The pinned constructor
and descending branch were also checked with a large-step version of
`material_pinching_limit_state.tcl`.

### Gamma random variables share the first inverse CDF starting distribution

In `SRC/reliability/domain/distributions/GammaRV.cpp`, `getInverseCDFvalue` uses a function-local static normal random variable for the initial guess. The first gamma inverse CDF call determines that guess for subsequent gamma variables even after the reliability domain is cleared. Strut preserves this lifetime in the Tcl and Python front ends. The lower-tail bisection also uses the pinned lower bound of 0.1. The gamma cases in `test_random_variables.py` exercise the pinned inverse calculation.

### Joint3D fixed and updated constraint matrices use different components

- Source `SRC/element/joint/MP_Joint3D.cpp`, the constructor and `applyConstraint`. The fixed constructor assigns two translation terms to row 1, overwriting the first and leaving row 2 zero. The updated matrix writes the terms to distinct rows.
- Strut preserves the fixed constructor's result for `LrgDsp=0`, updates the full matrix for `LrgDsp=1`, and projects the trial link to its original length for `LrgDsp=2`.
- Cases `strut_parity_elem_joint_3d_fixed`, `strut_parity_elem_joint_3d_updated`, and `strut_parity_elem_joint_3d_projected` compare six external displacements and the center spring histories under reversed loading.

### Inno3DPnPJoint derives local axes from position vectors

- Source `SRC/element/joint/Inno3DPnPJoint.cpp`, `formTransfMat`. The first and second nodes' coordinates relative to the global origin define the local Z and X axes. The cross product defines Y.
- Translating a joint while leaving its shape unchanged can change those axes. The displacement recorder applies the transpose on the stored local vector, which also exposes a nonorthogonal basis for some translated configurations.
- Strut uses the same position vectors and transpose. The `strut_parity_elem_inno_3d_joint` fixture checks external and internal displacement, element reactions, and nonlinear spring histories.

### WheelRail outputs active indices after advancing the wheel

- Source `SRC/element/elasticBeamColumn/WheelRail.cpp`, `commitState` and `getResponse`.
- The element commits the converged contact force and then advances to the next wheel location. Active indices, location and reported irregularity come from the new position. The force vector and other contact data still come from the converged position.
- Strut preserves that ordering. The `strut_parity_elem_wheel_rail` fixture crosses three boundaries and checks contact opening, closure and local force output.

### Axial LimitState adds accumulated load loss to the reported material stress

`SRC/material/uniaxial/limitState/LimitStateMaterial.cpp:506–536,810–815`
accumulates the positive force excess reported by the Axial curve each time the
curve remains active. It adds the accumulated value to the raw constitutive
stress, so the reported material stress can become tensile while its strain
remains compressive. Strut preserves the signed stress and strain adjustment.
The `material_limit_state_axial.tcl` fixture crosses the curve and reaches
residual capacity.

### Updated-Lagrangian yield-surface beam force recorders report zero

The 3.8.0 Tcl `inelastic2dYS01` factory produces an element with class tag
`-1`. Its `force` and `globalForce` element recorders produce six zero force
columns throughout the load history. The three-argument recorder dispatcher
in `SRC/element/Element.cpp` does not recognize `localForce`, so
`recorder Element -time ... localForce` writes only the domain time. The response handling in
`SRC/element/updatedLagrangianBeamColumn/UpdatedLagrangianBeam2D.cpp`
writes through `Information::theVector`, and `eleResponse` returns an empty
result. The direct `eleForce` path evaluates the actual resisting forces.
Strut preserves the observed recorder and query behavior. The
`strut_parity_elem_inelastic_yield_surface_beam01` fixture also checks the
actual base moment through `eleForce` at both ends of a yielded reversal.

### BeamGT repeats the full step curvature on each update

`SRC/element/masonry/BeamGT.cpp` in `BeamGT::update` adds the
curvature and shear strain computed from `Node::getIncrDisp()` to the
existing trial history each time Domain updates the element. The node
displacement is relative to the last commit, so even a zero Newton
correction at nonzero step displacement can change element stress.
`NormDispIncr` can accept that step with an unbalanced force. Strut
applies the same increments at solver displacement updates and uses
the converged state for the supported element responses.
`strut_parity_elem_beam_gt` exercises this behavior.

The same source constructor allocates three entries for `RR` while
`commitState` and `revertToLastCommit` access index three.
`setResponse` also allocates three global recorder entries, while
`getResponse` writes all six force components. The pinned Tcl process
segfaults with the global force recorder on this case. Strut retains
four committed material deformations and returns all six components
without overrunning storage. The parity case uses the supported local
force and deformation recorder paths.

`BeamGT::setResponse` replaces the requested end-material response with
the shear material response. Strut returns the shear material for any
material index. The same parity case requests end material 1 and
compares its response against the shear hinge.

### Gradient inelastic beam recorder fields differ between dimensions

In OpenSees Tcl 3.8.0, `GradientInelasticBeamColumn3d.cpp` records the
diagonal of the inverse nonlocal operator as `Hdiagonal`, while
`GradientInelasticBeamColumn2d.cpp` records the diagonal of the operator.
The spatial `localForce` also packs each end as axial force, bending
moment about y, bending moment about z, two shears, and torsion.
Strut preserves those values and ordering. The
`strut_parity_elem_gradient_inelastic_beam_spatial` case records both
quantities on a nonuniform Lobatto grid during a plastic reversal.

## HystereticSM declares an undersized recorder for backbone deformation maxima

- **Source** `material/uniaxial/HystereticSMMaterial.cpp:2437–2441,2537–2556`.
- **Effect** `defoDCRMax` registers an element recorder response with seven entries and returns 14 entries for the positive and negative backbone branches. The pinned Tcl binary aborts during a cyclic recording after the first reversal. The direct `eleResponse` query returns all 14 entries.
- **Strut** Supports the 14-entry direct query. The working `defoLimitStatesDCRMax` and `defoLimitStatesDCRMaxAbs` recorders are available for user-specified deformation limits.
- **Parity** `material_hysteretic_sm_limit_states.tcl` exercises the working recorder forms with cyclic reversals.

## Central-difference variants publish different nodal responses

`analysis/integrator/CentralDifferenceAlternative.cpp:192–236` updates
node displacement and half-step velocity while retaining the existing
nodal acceleration. `analysis/integrator/CentralDifferenceNoDamping.cpp:209–250`
updates node displacement only, with velocity and acceleration held
internally. Strut matches the two sets of published nodal responses.
The histories are checked by `strut_parity_integrator_central_difference_alternative`
and `strut_parity_integrator_central_difference_no_damping`.

## LoadControl BFGS secant starts from a singular linear system

`analysis/integrator/StaticIntegrator.cpp:69–83` does not assemble a
fresh tangent for `CURRENT_SECANT`. With LoadControl and a fresh
system, the first LAPACK pivot is singular. The BandGeneral and
FullGeneral wrappers copy the right-hand side into the solution first,
then compute `-info+1` for positive LAPACK errors. Thus a singular
first pivot returns success and BFGS proceeds with the right-hand side
as its nominal solution. Strut follows that behavior for unpenalized
BandGeneral and FullGeneral. `strut_parity_algorithm_bfgs_secant_loadcontrol`
checks the affected history on a cyclic elastoplastic spring.

## Response-spectrum scale is parsed but unused

`analysis/analysis/ResponseSpectrumAnalysis.cpp` stores `-scale` in
`m_scale` during construction, but `ResponseSpectrumAnalysis::solveMode`
computes the displacement using the tabulated acceleration directly.
Strut preserves the unscaled displacement. The Tcl and Python modal
command tests request a scale of three and verify the resulting
displacement and element force.

## TripleFrictionPendulumX reads uninitialized inner-slider velocity history

- **Source** `SRC/element/frictionBearing/TripleFrictionPendulumX.cpp:413–504,1671–1687,1799–1855`. Initialization zeros the series-slider displacement vectors and the outer speed accumulators, while the scalar inner displacement history used by the three-point difference is left uninitialized.
- **Effect** The first few inner velocity and heat-flux values can be indeterminate, and a nonfinite early flux can propagate through later temperatures and friction. A time rewind resets friction factors and restarts the convolution at the first post-rewind update.
- **Strut** Initializes all slider histories to zero and follows the pinned sampling order and time-rewind rules. An assembly at the start of a stage does not insert a temperature sample.
- **Tests** `test_triple_pendulum_x_sliding_laws` preloads and rewinds to a positive time, then records after warmup. Stale heap values still made the pinned inner-surface temperature infinite on Linux, so the test runs OpenSees with `MALLOC_PERTURB_=85`. Fresh allocations then hold near-zero bytes and the reference matches Strut's zero-initialized history. It compares reversed biaxial histories with pressure dependence, velocity dependence, both thermal geometries, and all three laws together.

### stripXML produces empty data and description files

The Tcl implementation in `SRC/tcl/commands.cpp` (`stripOpenSeesXML`) and the OpenSeesPy implementation in `SRC/interpreter/OpenSeesMiscCommands.cpp` (`OPS_stripOpenSeesXML`) open both requested output files, but their data and description writes are commented out. Pinned 3.8.0 returned success for a recorder XML file containing two nonzero data rows and left both outputs at zero bytes in both interpreters. Strut excludes this conversion from its working commands. There is no numerical parity case for it.

## Node coordinate changes leave element geometry and node bounds cached

The pinned `setNodeCoord` commands call `Node::setCrds(const Vector&)` in
`SRC/domain/node/Node.cpp`. That overload returns before the loop intended
to refresh elements. `domainChange` marks the analysis graph for rebuilding
and leaves each element's coordinate cache intact. `updateElementDomain`
calls `Element::setDomain` on every element. The domain's bounds remain
cached as well.

Strut reports edited coordinates immediately and retains the element geometry
until refresh. A live refresh currently supports a static LoadControl session
with massless `truss` or `corotTruss` elements and no multipoint or equation
constraints. `Truss::setDomain` captures committed nodal displacement on the
first refresh with a nonzero displacement difference. It adds the difference
to the chord on that refresh and retains the displacement offset on following
refreshes, when the chord comes directly from node coordinates. Other live
element refreshes need element-specific handling. See
`tests/unit/test_node_coordinates.py` for the pinned Tcl and Python cases.

## sdfResponse uses a time-series duration as an absolute endpoint

- **Source** `SRC/analysis/analysis/SDFAnalysis.cpp:160–167`, `SRC/domain/pattern/PathSeries.cpp:391–406`, and `SRC/domain/pattern/TrigSeries.h:65–68`.
- **Effect** By default the oscillator starts at the series start time and stops at its duration, even when the duration excludes a nonzero start offset. For instance, a Trig series running from 0.12 to 0.76 drives the oscillator only until 0.64 unless `-tend` specifies otherwise.
- **Strut** Uses the same start time and endpoint. The output time of peak acceleration counts increments from the oscillator start.
- **Tests** `test_python_sdf_response` checks a Trig series with a nonzero start, an explicit-time Path, and the endpoint override.

## ElasticBeam2d subtracts the stored excitation load twice in eleDynamicalForce

- **Source** `SRC/element/elasticBeamColumn/ElasticBeam2d.cpp:997–1004,1081–1084` and `SRC/element/elasticBeamColumn/ElasticBeam3d.cpp:1049–1064,1160`.
- **Effect** The 2D inertia-inclusive routine calls the ordinary resisting-force routine, which already subtracts the stored excitation load, then subtracts it again. The 3D routine subtracts it once through the ordinary resisting force.
- **Strut** Uses two contributions of the element excitation vector for an ordinary 2D beam and one for an ordinary 3D beam.
- **Tests** `test_ele_dynamical_force[elasticBeamColumn-True]` compares a consistent-mass beam with a uniform-excitation history, including the fixed-end force.

## GiD export selects mesh types using the external node count

Both `SRC/tcl/commands.cpp::printModelGID` and
`SRC/interpreter/OpenSeesOutputCommands.cpp::OPS_printModelGID` label nine-node
elements as linear and four-node elements as quadrilaterals regardless of
dimension. An eight-node group is emitted when a class named `Brick` exists,
and then includes every eight-node element in the selected range. Both frontends
emit all domain coordinates in each group even if the range selects no elements.
Strut follows these rules. The Tcl and Python cases in `tests/unit/test_gid.py`
compare the range filter, repeated coordinate blocks and appended output.

## KrylovNewton uses the transformed residual when the least-squares system is singular

- **Source:** `analysis/algorithm/equiSolnAlgo/accelerator/KrylovAccelerator.cpp:218–274`.
- **Effect:** The accelerator treats only negative `DGELS` status values as errors. With a zero diagonal in the triangular factor, LAPACK leaves the transformed right-hand side in place and returns a positive status. KrylovNewton still uses those entries to form the correction.
- **Strut** Uses the returned right-hand side for every nonnegative DGELS status, including nearly singular factors. The Householder fallback also preserves the transformed right-hand side for a zero diagonal.
- **Tests** `test_analysis_counters_tcl` compares correction-norm traces at the default subspace dimension and at `-maxDim 1`. Example3b reaches a nearly singular subspace on its KrylovNewton retry after 25 displacement-control steps.

## Force-based beam displacement queries inherit coordinate transformation quirks

- **Source** `SRC/element/forceBeamColumn/ForceBeamColumn2d.cpp:3056–3060,3361–3431`, `ForceBeamColumn3d.cpp:3121–3129,3365–3451`, and `SRC/coordTransformation/CorotCrdTransf2d.cpp:1133–1146` and `CorotCrdTransf3d.cpp:2167–2184`.
- **Effect** The 2D force beam always returns global components, even with `-local`. The Corotational transforms return zero vectors from their point-displacement stubs after a beam bends.
- **Strut** Matches both behaviors. For linear and PDelta transforms it integrates section curvatures and includes the translations of both end nodes.
- **Tests** `test_python_curvature_displacements` compares bent 2D and 3D beams with Linear, PDelta, and Corotational transforms. `test_tcl_section_displacement` also checks local output and the empty result for an element without the response.

- **stripXML produces empty files.** Both output operations in `SRC/tcl/commands.cpp` (stripOpenSeesXML) and `SRC/interpreter/OpenSeesMiscCommands.cpp` (OPS_stripOpenSeesXML) are commented out. The released Tcl executable and Python wheel truncate both output files even with numerical rows inside a valid Data block. Strut reproduces that behavior for readable inputs. It reports an error for unreadable inputs, where the reference may loop on failbit. The regression is `test_strip_xml_recorder_outputs`.

### Removing an MPC by tag retains the upstream tag counter

`SRC/tcl/commands.cpp` and `SRC/interpreter/OpenSeesMiscCommands.cpp` call
`Domain::removeMP_Constraint` for `remove mp -tag` and discard its returned
pointer. `Domain::removeMP_Constraints` deletes objects when removing by node.
`MP_Constraint::~MP_Constraint` resets the static tag counter only when its
instance count reaches zero. Consequently, a successful tagged removal can
keep tags increasing across `wipe`. Strut reproduces the visible tag sequence
without retaining removed rows. Coverage includes `test_tcl_public_constraint_tags`.

### FileDatastore checkpoints use different domain header widths for save and restore

`SRC/domain/domain/Domain.cpp` writes a 17-integer domain header in
`Domain::sendSelf` but constructs a 15-integer header in
`Domain::recvSelf`. `FileDatastore::sendID` and `FileDatastore::recvID`
select files by integer count, so the release can save an ordinary checkpoint
and fail immediately when it restores that checkpoint. This happens before
or after `wipe` and in a new process. Strut emits the 17-integer record and
looks for the 15-integer record on restore, matching the released behavior.
For supported domain objects, a legacy-sized header with the corresponding
topology and state records restores the actual committed domain. This is
covered by `test_native_file_database_persistence` and
`test_tcl_file_database_restore`.

## Stochastic Tcl time-series tags and discretized scaling

The Tcl reliability parsers in `SRC/domain/pattern/TclSeriesCommand.cpp` construct both
`SimulatedRandomProcess` and `DiscretizedRandomProcess` with tag zero. The direct
`timeSeries` command forwards the arguments without consuming an explicit tag, so
Strut uses the inline argument order and assigns tag zero for standalone Tcl series.
OpenSeesPy uses the explicit-tag factories. Inline Tcl patterns and tagged Python
patterns cover the separate entry points.

`DiscretizedRandomProcessSeries::setParameter` in
`SRC/domain/pattern/DiscretizedRandomProcessSeries.cpp` computes a normalized scale
when adding kick-in times, then overwrites it with the supplied maximum deviation.
Strut uses the supplied deviation directly. The stochastic truss parity case exercises
two kick-in times and nonunit deviation. In the same case an uninitialized series
returns zero even when its specified mean is nonzero, matching `getFactor`.

## Tcl remesh accepts arguments without changing the domain

`TclCommand_remesh` in `SRC/modelbuilder/tcl/TclModelBuilder.cpp` leaves its
meshing body commented out. Tcl OpenSees 3.8.0 registers the command when a model
is declared, errors without any arguments, and accepts arbitrary nonempty
arguments without modifying the domain. Strut matches this behavior in the Tcl
remesh parity test.

## FORM Armijo requires a merit checker without evaluating it

- **Source** `SRC/reliability/analysis/stepSize/ArmijoStepSizeRule.cpp`, `computeStepSize`, and `SRC/reliability/analysis/designPoint/SearchWithStepSizeAndStepDirection.cpp`, `doTheActualSearch`.
- **Effect** After the initial fixed steps, the design-point search adds every geometrically reduced increment to the current point. The reduction counter persists across iterations, and the step rule never calls the configured merit checker.
- **Strut** Requires merit configuration for Armijo and follows the same increment and counter behavior.
- **Tests** The Armijo FORM probe exercises a two-reduction rule on a linear limit state with a five-iteration search.

## FORM Secant projection leaves evaluator parameters at the previous point

- **Source** `SRC/reliability/analysis/rootFinding/SecantRootFinding.cpp`, `findLimitStateSurface`.
- **Effect** The algorithm computes transformed trial coordinates without updating evaluator parameters. Repeated evaluations can therefore report the same limit-state value even as the iterate moves.
- **Strut** Preserves the evaluator parameter namespace on the Secant path and follows the same projection loop and step limit.
- **Tests** The GradientProjection FORM probe exercises Secant in Tcl and OpenSeesPy with a linear limit state and a two-iteration search.

## SQP search fails on the first FORM iteration

The pinned Tcl and Python frontends accept the SQP search direction and merit checker. On a linear one-variable FORM problem, both processes terminate with SIGSEGV on the first iteration. `SRC/reliability/analysis/direction/SQPsearchDirectionMeritFunctionAndHessian.cpp:133–151` indexes the empty Hessian before allocating its rows. Strut excludes this search configuration. The Armijo, GradientProjection and PolakHe comparison cases use the working direction and merit-checker combinations.

## Truss loses its initial geometry shift when its domain is refreshed

`Truss::setDomain` in `SRC/element/truss/Truss.cpp` incorporates a nonzero
committed displacement into the reference chord only on the call that first
captures it. A later call uses the coordinate chord while
`Truss::computeCurrentStrain` still subtracts the original committed displacement.
Strut preserves the initial strain subtraction and changes the reference chord
on refresh. The truss initial-displacement parity cases cover capture both at
creation and during `updateElementDomain`.

## Tcl print -JSON requires a destination

- **Source** `SRC/tcl/commands.cpp:2105–2131`, in `printModel`.
- **Effect** The uppercase `-JSON` option advances beyond the last argument when no filename follows. In the pinned Tcl executable a standalone `print -JSON` can crash while the parser accesses that argument.
- **Strut** Returns a Tcl error if JSON output has no destination. Both Tcl aliases accept an explicit filename, and the OpenSeesPy argument behavior is independent.
- **Tests** The Tcl print probes use `print -JSON -file` and `printModel -JSON` with destinations. A separate pinned subprocess establishes the standalone failure.

## Normal PDFs share the first NormalRV prefactor

- **Source** `SRC/reliability/domain/distributions/NormalRV.cpp:114–121` creates a function-static PDF prefactor from the first object's standard deviation. The Tcl standard-normal query and `SRC/reliability/analysis/analysis/SORMAnalysis.cpp:139` call this same method.
- **Effect** The first PDF evaluation sets the normalization for all later normal densities in that process. The exponent continues to use the requested object's mean and standard deviation. `wipeReliability` does not reset the prefactor.
- **Strut** Uses the same process-wide prefactor across normal density queries, SORM, and Tcl system reliability calculations.
- **Tests** The Python and Tcl normal PDF tests evaluate a first deviation of two and a second deviation of four across a reliability reset. The independent distribution statistics case starts each normal oracle in a fresh process.

## Pile soil generators keep the parent depth and prioritize the final multiplier
`PySimple1Gen::GetPySimple1` and `TzSimple1Gen::GetTzSimple1` in
`SRC/material/uniaxial/PY/` integrate over ten sublayers. The capacity functions
use the spring node's depth while each sublayer supplies its own material
properties and effective stress. A nonmatching final multiplier row resets the
factor to one even when an earlier row matched. The generators print damping
from the final sublayer, which also supplies p-y drag and t-z half-displacement.
The pattern writers retain the prior load or displacement mode until they
encounter another matching row. Strut preserves these rules. The pile soil generator tests exercise multiple
material layers, overlapping output modes, and more than one multiplier row.

## Tcl correlationStructure rejects a valid vectorProduct file

- **Source** `SRC/reliability/tcl/TclReliabilityBuilder.cpp:1404–1438` counts numeric entries in `correlationVector.txt`, reopens the file in a second stream, then checks the first stream's failure flag.
- **Effect** Reading a nonempty file to EOF leaves the first stream failed, so the branch exits before creating any coefficients. Adding a padding entry does not change the outcome.
- **Strut** Rejects the broken `vectorProduct` form. The four homogeneous structures and `correlateGroup` round each coefficient to five decimal places before evaluating the Tcl `correlate` command, as in the release.
- **Tests** `test_tcl_cutsets_and_correlation_structures` checks the `vectorProduct` error with a valid file and compares the successful Nataf transforms against pinned Tcl.

### Tcl IGA Patch can return a conversion error string on success

`SRC/modelbuilder/tcl/TclModelBuilder.cpp::TclCommand_IGA` returns success after
dispatching a `Patch`. The variable-length numeric reads in
`SRC/domain/IGA/IGASurfacePatch.cpp::OPS_IGASurfacePatch` can leave the most
recent numeric conversion error in the Tcl result when the next option
terminates a numeric list. The patch and its shell elements are still added to
the domain. Strut preserves that Tcl result for the supported elastic patch
form. This behavior is exercised by `test_tcl_iga_loaded_plane_stress_patch`.

Passing a three-dimensional solid material such as `ElasticIsotropic3D` also
creates the topology in pinned Tcl. The shell calls the material's untyped
`getCopy()` and uses its stress in three-component shell operations
(`SRC/element/IGA/IGAKLShell.cpp`). The 3D stress dimension is incompatible and
the loaded plate returns `-3` with nonfinite resisting force. The working Tcl
parity case wraps `ElasticIsotropic` with `nDMaterial PlaneStress`. Strut rejects
the direct 3D material in its elastic patch implementation.

### Retired Tcl interface creation modes can corrupt the domain

`SRC/element/UWelements/Tcl_generateInterfacePoints.cpp::Tcl_generateInterfacePoints`
has commented-out element constructors for several modes. When a sample
intersects a solid, those branches may pass the previously visited solid to
`Domain::addElement` and delete it after the duplicate insertion fails. The
domain retains a pointer to the deleted element. Pinned Tcl 3.8.0 reproduced
the error and a subsequent segmentation fault with a beam through a
`stdBrick` for the default, `-penalty`, `-lPenalty`, `-AL`, `-embed`, `-gAL`,
`-contact`, and `-gContact` forms.

The same geometry generated valid elements and solved a loaded static step
with `-gPenalty`, `-gLagrange` (also `-lagrange`), and `-ElastoPlastic`.
For eight contact samples with `-startTag 10`, each successful form creates
element 18. The Lagrange form also creates two multiplier nodes. Displacing
the beam clear of the solid produced a successful empty Tcl result and
preserved all existing elements and nodes. Strut currently leaves these
interface-generation forms unsupported, including the domains that would
trigger the upstream use-after-free.

## System reliability series bounds read only one triangle of pair probabilities

- **Source** `SRC/reliability/analysis/analysis/SystemAnalysis.cpp:203–217,247–305` fills only the upper triangle and then indexes the matrix in randomly permuted order.
- **Effect** Permutations that consult the lower triangle see zero pair probabilities. Series bound extrema can depend on time-seeded ordering and can look looser than the symmetric formulas.
- **Strut** Preserves the upper-triangle calculation, random permutation search and PCM/IPCM estimates separately.
- **Tests** The correlated three-component system reliability probe verifies the PCM/IPCM series estimate and observes the reported bounds; the exact file comparison covers deterministic parallel and cutset results.

## File-based system reliability stops before reporting multiple cutsets

- **Source** `SRC/reliability/analysis/analysis/SystemAnalysis.cpp:461–467` rejects the inclusion-exclusion permutations when both beta and rho filenames were supplied. The analysis command in `SRC/reliability/tcl/TclReliabilityBuilder.cpp:4096–4099` returns Tcl success after calling the method.
- **Effect** A valid two-cutset, file-based input returns success and leaves the report absent.
- **Strut** Returns success without writing a report for the same combination. Domain-based cutsets perform their inclusion-exclusion calculation.
- **Tests** The pinned file-cutset probe uses three tabulated components and singleton cutsets referring to components 1 and 2.

## Tcl reliability sampling leaves evaluator parameters unchanged

- **Source** `SRC/reliability/analysis/analysis/MonteCarloResponseAnalysis.cpp:176–221` and `SRC/reliability/analysis/analysis/GFunVisualizationAnalysis.cpp:530–558`.
- **Effect** Monte Carlo writes transformed samples to its output file, then resets the model and runs the callback without assigning those samples to Tcl parameters. Function visualization computes grid coordinates, but evaluates the limit state with the existing parameters. After FORM, a plain Tcl evaluator therefore reports the final perturbation value at every grid point. With Secant surface visualization that same stale value can cause the projection to fail and return NaN.
- **Strut** Preserves the order of the Monte Carlo callback and uses the existing evaluator state for visualization. The `-convResults` visualization branch crashes in pinned Tcl 3.8.0 on the two-variable FORM case. The alternate `safeguardedZeroFinding` branch skips construction of the analysis object because it is commented out in `SRC/reliability/tcl/TclReliabilityBuilder.cpp:5038–5064`. Strut rejects those options.
- **Tests** `test_tcl_reliability_sampling_and_visualization` compares seeded Monte Carlo samples, callback parameters, function grids and paths, and the failed X and Y surface projections with pinned Tcl 3.8.0.

## Incomplete standalone Tcl reliability analyses

In `SRC/reliability/tcl/TclReliabilityBuilder.cpp:5465–5482`, the standalone
`computeHessian -FDM` calculation and matrix output are commented out. A valid
two-variable design point produces two blank lines. Strut preserves that file
output. The separate
`hessianEvaluator FiniteDifference` path does compute a Hessian for
`findCurvatures curvatureFitting`.

`transformXtoU` in the same source file at lines 5777–5789 passes an unsized
output vector to the selected transformation. Two-variable runs with
`AllIndependent` and `Nataf` both terminate with SIGSEGV.
`runOrthogonalPlaneSamplingAnalysis` uses an uninitialized design point pointer
at lines 4503–4512 and crashes with a configured search and generator. Pinned
two-variable probes of `runDP_RSM_SimTimeInvariantAnalysis`,
`runDP_RSM_SimTimeVariantAnalysis`, and `runMultiDimVisualPrinPlane` also
terminate with SIGSEGV on their ordinary supplied-design-point paths. Their
analysis sources leave Hessian initialization commented out. Strut does not
register these crash-only commands.

## Tcl outcrossing has no time step and repeats the limit-state expression

- **Source** `SRC/reliability/domain/functionEvaluator/FunctionEvaluator.cpp:492–504` and `SRC/reliability/analysis/analysis/OutCrossingAnalysis.cpp:120–122, 225–335`.
- **Effect** The Tcl evaluator inherits a zero time step. The ordinary two-search method evaluates the original limit state twice because adding the velocity term is commented out. It can report a nonzero crossing rate at each row, with zero total time and occupancy. The Koo formula divides by zero at the same time step and reports NaN.
- **Strut** Repeats the original design-point search and preserves the zero-time and NaN report fields.
- **Tests** `test_tcl_fitted_curvatures_and_outcrossing` compares both methods against pinned Tcl on two- and three-variable nonlinear limit states. It also compares the two finite-difference Hessian entry points, one via curvature fitting and one via the standalone blank report.

## Tcl curvature by search has no last search state

`SRC/reliability/analysis/curvature/CurvaturesBySearchAlgorithm.cpp:91–150`
leaves the previous FORM iterates and normals zero because their lookup is
commented out. In the two-variable pinned probe, `findCurvatures
bySearchAlgorithm 2` gives two infinite curvatures, and SORM prints a failure
probability of zero for the same limit state that yields 0.10163 with
`curvatureFitting`. Strut preserves the requested count and applies this infinite curvature in SORM.
The Tcl curvature and OpenSeesPy FORM/SORM regression cases check the resulting
probability and reliability index.

## Global embedded-beam Lagrange multipliers have zero resisting force

`SRC/element/UWelements/EmbeddedBeamInterfaceL.cpp` in `getResistingForce`
populates the solid and beam entries from the multiplier displacements and
leaves the multiplier entries zero, even though `setDomain` sets their tangent
rows. Strut assembles those tangent rows and leaves the corresponding resisting
forces zero. This affects Tcl `generateInterfacePoints -gLagrange` and its
`-lagrange` alias, including `eleForce` and analysis with imposed displacement.

## Embedded elastoplastic beam interface does not commit its material points

`SRC/element/UWelements/EmbeddedEPBeamInterface.cpp` in `commitState` calls
the base element method without committing the copied ND materials.
`revertToLastCommit` and `revertToStart` also leave those copies alone. Strut
keeps the constitutive trial state independent at each contact point and skips
material commit and revert for this element, matching multi-step Tcl
`generateInterfacePoints -ElastoPlastic` parity.

### Tcl updateMaterials rebroadcasts an existing material value for integer input

`SRC/domain/component/TclUpdateMaterialCommand.cpp::TclCommand_UpdateMaterialsCommand`
uses `Parameter::update(int)` when Tcl parses the value as an integer.
That overload leaves the double slot as set by the last accepting element's
`setParameter`. Verified Elastic and Steel01 setters read the double slot,
so the command assigns the last element's prior value to all matching
element copies. A decimal value updates the same copies with the supplied
number and leaves the unsuccessful integer parse's diagnostic in the Tcl
result. The prototype stays unchanged for subsequent elements.
Strut follows these paths in `test_update_materials_committed_truss_copies`.

## Tcl and OpenSeesPy choose different UniformExcitation differentiation steps

- **Source** `SRC/domain/pattern/TclPatternCommand.cpp:276–340` calls the default `GroundMotion` constructor, whose time step is 0.01 in `SRC/domain/groundMotion/GroundMotion.h:54`. `SRC/domain/pattern/UniformExcitation.cpp:101–172` instead passes the most recently supplied series' `getTimeIncr(0.0)` from the shared factory used by OpenSeesPy.
- **Effect** With velocity or displacement input, Tcl and Python can produce different acceleration histories for the same series and explicit integrator. Uniform excitation's pattern factor scales the excitation and its load-factor query. Its initial nodal velocity remains unscaled.
- **Strut** Follows each frontend's step selection, differentiates using the chosen series integrator, and applies the pattern factor to translational and rotational excitation contributions.
- **Tests** `test_uniform_excitation_motion.py` compares loaded Tcl and OpenSeesPy systems using a 0.02-second path, velocity differentiation, Simpson displacement differentiation, and constant 2D and 3D rotational excitation.

### MillerNewton uses a fixed tangent for each step

Pinned Tcl and OpenSeesPy construct `MillerNewton` with a null accelerator in
`SRC/tcl/commands.cpp::specifyAlgorithm` and
`SRC/interpreter/OpenSeesCommands.cpp::OPS_MillerNewton`. The selected
`-increment` tangent is formed once per step. `-iterate` and `-maxDim` do
not change the corrections. Strut matches the pinned current and initial
tangent forms in `test_miller_newton_uses_only_the_increment_tangent`.

## Analytical time series have optional tags and private inline instances

- **Source** The analytical factories in `SRC/domain/pattern/*Series.cpp` default the tag to zero. `SRC/domain/pattern/TclSeriesCommand.cpp:94–169, 390–415` constructs inline instances without registering them globally. `SRC/interpreter/OpenSeesTimeSeriesCommands.cpp:107–143` checks its argument count before calling the shared factory.
- **Effect** Tcl accepts bare `timeSeries Constant` and `timeSeries Linear`. OpenSeesPy accepts their tagless factor forms but requires an argument after the type. Tcl inline series remain private even when an explicit tag appears in their definition.
- **Strut** Preserves the standalone tag-zero behavior and keeps inline definitions separate from the public tag namespace.
- **Tests** `test_optional_time_series.py` compares loaded tag-zero series with pinned Tcl and OpenSeesPy and tests an inline tag that is later reused for a public series.

## VariableTransient can overshoot its requested duration

`SRC/analysis/analysis/VariableTimeStepDirectIntegrationAnalysis.cpp` uses
`numSteps * dt` as the stopping threshold for accumulated accepted increments.
It takes the whole next increment even if it exceeds the remaining duration.
Its minimum-step clamp subtracts machine epsilon so a failed minimum retry
returns immediately. Strut uses the same rules for the adaptive `analyze`
form and preserves the time and response of the last successful step.
With the Linear algorithm and a fresh convergence test, the iteration count
stays at zero and the next increment is clamped to the maximum.
`test_variable_transient_live[linear]` covers that behavior.

## Tcl ignores a lone Lagrange coefficient

`SRC/tcl/commands.cpp::specifyConstraintHandler` reads Lagrange coefficients
only when exactly two are supplied. OpenSeesPy uses
`SRC/analysis/handler/LagrangeConstraintHandler.cpp::OPS_LagrangeConstraintHandler`,
which reads the first coefficient independently. Strut matches both frontends.
The Tcl static multiplier tests check the default matrix for a lone coefficient
and the scaled saddle-point matrix for an explicit pair.

## GimmeMCK can report success for a singular FullGeneral matrix

- **Source** `analysis/integrator/GimmeMCK.cpp:117–170, 193–220, 324–368`, `system_of_eqn/linearSOE/fullGEN/FullGenLinLapackSolver.cpp::solve`, and `analysis/algorithm/equiSolnAlgo/Linear.cpp::solveCurrentStep`.
- **Effect** GimmeMCK and ZZTop keep the domain at its current time and discard the solve correction. FullGeneral returns `1 - INFO` for a singular LAPACK pivot. A zero first pivot therefore reports success to Linear, while a later zero pivot produces analyze status `-3`. Both cases expose the assembled matrix and unsolved RHS. Newton fails if its convergence test calls for a second correction.
- **Strut** Preserves the matrix for inspection, the unadvanced time and nodal response, and the status of the tested FullGeneral forms.
- **Tests** `test_gimmemck.py` exercises first and later zero pivots, weighted matrices, a nonzero residual, and subsequent unloading of a yielded Steel01 truss.

## Lagrange coefficients belong to the current analysis

Tcl's `SRC/tcl/commands.cpp::specifyConstraintHandler` assigns a new
handler pointer without replacing the handler already owned by the
analysis. The OpenSeesPy path rejects replacement in
`SRC/interpreter/OpenSeesCommands.cpp::setHandler`. Both continue
using the established coefficients until `wipeAnalysis`. Strut retains
those coefficients while the analysis is active and rebuilds the
multiplier tangent when a replacement analysis selects new coefficients.
The applied-SP and analysis-lifetime regressions check this behavior.

## Repeated Tcl Static analysis retains the original constraint handler

- **Source** `tcl/commands.cpp:2461–2468,3746–3806` replaces the configured handler on `constraints` and returns early from a repeated `analysis Static`. `analysis/handler/PlainHandler.cpp:89–99,125–139` warns on a nonhomogeneous SP and assigns its DOF equation ID −1.
- **Effect** When the original handler is Plain, an SP introduced after gravity holds the last committed displacement throughout cyclic LoadControl. The prescribed series does not drive the displacement.
- **Strut** Retains the active Tcl static handler and excludes those SP equations from the LoadControl increments even if a disjoint `equalDOF` uses the Transformation layout. A patterned Plain SP sharing a DOF with an MP constraint raises a specific error.
- **Tests** `gallery_framecycling_column_cycles` compares the resulting displacement and reaction histories. `strut_parity_plain_pattern_sp` introduces SPs alongside a disjoint `equalDOF`.

## Freezing a Tcl load pattern keeps its SP constraints

- **Source** `domain/domain/Domain.cpp` in `setLoadConstant` and `removeLoadPattern`, `domain/pattern/LoadPattern.cpp` in `setLoadConstant`, and `tcl/commands.cpp` and `analysis/analysis/StaticAnalysis.cpp` in the eigen dispatch and solve.
- **Effect** `loadConst` freezes the pattern's factor and keeps its SPs. Removing the pattern triggers renumbering and releases its SP DOFs. With an existing static analysis, `eigen` uses that analysis's handler and omits the Plain SP DOFs from stiffness and mass assembly, even for nonhomogeneous SPs.
- **Strut** Keeps frozen Plain SPs by pattern tag and uses the reduced equation set for modal queries. Removal of a frozen pattern carrying nodal or elemental loads remains unsupported.
- **Tests** `strut_parity_plain_pattern_sp` checks the reduced eigenvalue and system size, displacement under a new load with a frozen SP, and displacement after removing its pattern. `strut_parity_plain_pattern_sp_staged` checks the same constraint lifetime and eigenvalue in staged Tcl evaluation.

## Tcl generalized explicit HHT can retain the default after rejecting an option

- **Source** `SRC/tcl/commands.cpp:5174–5183` calls the factories in `SRC/analysis/integrator/HHTGeneralizedExplicit.cpp:47–87` and `HHTGeneralizedExplicit_TP.cpp:47–76`. Only the first factory accepts the additional `-updateElemDisp` token.
- **Effect** The pinned Tcl command can return success after the TP factory rejects `-updateElemDisp`. A later transient analysis may use its default Newmark integrator. The resulting displacement and acceleration differ from the documented two- or four-coefficient TP forms.
- **Strut** Requires the two supported TP argument forms and supports optional `-updateElemDisp` for the non-TP integrator.
- **Tests** `test_hht_generalized_explicit.py` compares five loaded steps for both coefficient forms, including the non-TP element-force difference when element displacement is updated.

## Single-rank OpenSeesPy MPIDiagonal accepts zero pivots

The serial `system Diagonal` implementation in
`system_of_eqn/linearSOE/diagonal/DiagonalDirectSolver.cpp::solve` rejects
pivots with magnitude at most `1e-18`. The pinned Tcl `MPIDiagonal` alias
uses this same serial solver. The pinned OpenSeesPy wheel instead uses
`MPIDiagonalSolver.cpp::solve`, which directly inverts each pivot and can
report success with an infinite displacement for a zero pivot. Strut uses
the corresponding serial or single-rank pivot rule. The MPI source also
stores the first equation count in a function-local static variable. Strut
sizes storage for each model. `test_diagonal_soe.py` covers these pivot and
frontend differences alongside coupled static and Newmark analyses.

## Tcl Plain patterns gate scaling on the total argument count

`SRC/domain/pattern/TclPatternCommand.cpp` reads `-fact` or `-factor` only when
exactly two arguments precede the final body after the series. With extra
arguments, it still evaluates the final body and uses a scale of one. Strut
matches that parsing in Tcl batch and live modes. The loaded shared-series
case in `test_plain_pattern_factor.py` exercises both forms.

## MVN system reliability can stop with a zero intersection estimate

- **Source** `SRC/reliability/analysis/analysis/system/MVNcdf.cpp::MVNcdffunc` seeds its generator with `time(NULL)` and tests the estimated integration error after five samples. `SRC/reliability/analysis/misc/MatrixOperations.cpp::computeCholeskyAndItsInverse` warns about a nearly singular pivot and continues.
- **Effect** For rank-deficient component correlations, the conditional probability can round to zero over much of the sampled domain. Five initial zero weights give zero estimated error. The resulting zero intersection leaves the cutset union estimate equal to its upper bound even when the cutsets overlap.
- **Strut** Preserves the release's stopping rule. An isolated fixed-clock probe of the same rank-deficient three-component system yielded the same report in both engines for six seeds, including one that stopped with zero intersection.
- **Tests** `test_tcl_system_reliability_algorithms` uses three linearly independent component gradients so separate wall-clock seeds can be compared at the existing tolerances.

### Tcl nodal `load -const` is parsed as an extra force

The pinned OpenSees 3.8.0 Tcl executable rejects the trailing `-const` in
`RCFrame1.tcl`. In `SRC/modelbuilder/tcl/TclModelBuilder.cpp`,
`TclCommand_addNodalLoad` derives the force count from `argc - 2` and tries
to parse the option as a floating-point force before reaching its option
handler. Strut reports the unsupported Tcl option when it reads the load.
The `opensees_source_rc_frame_1` and `opensees_source_rc_frame_2` parity cases
already normalize these all-constant load patterns to a Constant time series
in `scripts/direct_tcl_support.py`. The CLI regression exercises the original
`RCFrame1.tcl` file.

## The LAPACK linear solvers accept failure at the first pivot

- **Source** `system_of_eqn/linearSOE/fullGEN/FullGenLinLapackSolver.cpp:107–135`, `bandGEN/BandGenLinLapackSolver.cpp:114–145`, and `bandSPD/BandSPDLinLapackSolver.cpp:105–134` within `system_of_eqn/linearSOE/`.
- **Effect** The solvers copy the right-hand side to the solution before calling LAPACK. They return `1 - info` when LAPACK rejects the factorization, so a rejection at pivot one returns zero and the algorithm uses the unchanged right-hand side. A convergence test can accept that update.
- **Strut** Uses the unchanged right-hand side for this LAPACK status. Other rejected pivots reach the analysis failure path.
- **Case** `singular_elastic_pp` checks the return value, time and displacement after each step for these systems and for ProfileSPD, UmfPack and SparseGeneral.

## SparseSYM aborts in the allocator on a one-equation ElasticPP spring

- **Source** `system_of_eqn/linearSOE/sparseSYM/SymSparseLinSOE.cpp` owns the sparse block storage. `SymSparseLinSolver.cpp:97–109` defines the failure return from the numerical factorization. The precise allocation responsible for the allocator diagnostic was not isolated.
- **Effect** Both pinned Tcl and OpenSeesPy 3.8.0 terminate with `free(): invalid size` on the one-equation spring used in `singular_elastic_pp` when run with SparseSYM.
- **Strut** Reports a rejected tangent as analyze status `-3` and retains the committed state.
- **Case** `test_session_returns_singular_tangent_failure` exercises SparseSYM directly, since the reference process cannot generate a trace.

## ARPACK mode signs can depend on earlier eigen calls in the process

- **Source** `system_of_eqn/eigenSOE/ArpackSolver.cpp:205–236, 370–382` asks ARPACK to choose the starting residual and extracts the returned Ritz vectors. In the bundled reference source, `OTHER/ARPACK/dgetv0.f:164, 203–206, 236` saves and advances the random seed across calls.
- **Effect** Rebuilding the same two-storey portal frame with `wipe` before each `eigen(4)` in one OpenSeesPy 3.8.0 process gives mode 1 node 3 horizontal components of `+0.440364015`, `-0.440364015`, `+0.440364015`, `-0.440364015`, `+0.440364015`. Eigenvalues agree to numerical precision.
- **Strut** Keeps the orientation produced by its eigensolver. The assembled stiffness and mass do not determine which of the OpenSees orientations will occur.
- **Case** `test_node_range_eigen_recorder` covers the signed output of one `eigen 2` call in a fresh Tcl process.

## Ordinary nodal reactions include mass-proportional Rayleigh damping

- **Source** `domain/node/Node.cpp:2167–2192` handles flag 0 in a separate `if`, then enters the `else` attached to flag 1. `recorder/NodeRecorder.cpp:547–552` and `recorder/EnvelopeNodeRecorder.cpp:548–553` select the flag when a recorder samples.
- **Effect** A `reaction` recorder adds the nodal mass-proportional damping term even though it omits inertia and element Rayleigh forces. Its sample replaces the stored reaction at every node. The `nodalRayleighForces` response has the opposite sign and leaves the stored reactions alone.
- **Strut** Includes the nodal damping term and updates `nodeReaction` from the domain reaction sample.
- **Cases** `test_reaction_recorder_responses_match_opensees` compares recorder files and the stored reactions on a damped Tcl truss. `test_transient_reaction_recorder_matches_across_frontends` compares ordinary reaction recorder files across staged Tcl, live Tcl and OpenSeesPy.

## ARPACK can return a mode after the shift solve fails

- **Source** `system_of_eqn/eigenSOE/ArpackSolver.cpp:247–277` consumes the linear system's solution vector without propagating a negative solve status through reverse communication.
- **Effect** With one fixed node, one grounded elastic spring of stiffness 100, a separate free node, and unit masses at both free nodes, OpenSeesPy's default `eigen(1)` emits ProfileSPD pivot warnings and returns `[1.0]`. The same model with UmfPack reports an eigen error. The difference depends on what the linear solver leaves in its solution buffer.
- **Strut** The current planar eigensolver returns `[100.0]` with ProfileSPD for this model, and the mode-shape query raises a catchable error. This discrepancy remains open. `modal_singular_shift` covers the catchable error on the UmfPack path with an massless free equation.

## All-section matrix responses can dereference a null vector

- **Source** The 2D and 3D force-based and displacement-based beam-column classes build a `CompositeResponse` for an unnumbered `section` query. `recorder/response/CompositeResponse.cpp` only initializes output storage for scalar, vector and ID responses, yet accepts matrix children. `element/Information.cpp` dereferences the resulting null vector in `getData()`.
- **Effect** OpenSeesPy 3.8.0.0 exits with SIGSEGV on `section stiffness` and `section flexibility` for these planar and spatial elements. The pinned Tcl 3.8.0 binary also exits with SIGSEGV on these unnumbered spatial matrix queries and on the unnumbered planar stiffness query.
- **Strut** Returns an empty result for these unnumbered forms. Numbered matrix queries use the selected section's response.
- **Cases** The `forceBeamColumn` and `dispBeamColumn` cases in `scripts/check_element_responses.py`.

## Planar beam and spring response spellings differ by class

- **Source** `element/elasticBeamColumn/ElasticBeam2d.cpp` registers `deformatons` in `setResponse`. `element/zeroLength/ZeroLength.cpp` registers `globalForces` and `globalforces`. `element/truss/CorotTruss.cpp` registers `localForces` in the same branch as `axialForce`.
- **Effect** The elastic beam accepts the misspelled response. The zero-length element rejects `globalForce`. The corotational truss returns a scalar axial force for `localForces` and rejects `localForce`.
- **Strut** The query routing preserves those class-specific spellings. The regular truss returns a local end-force vector for both spellings.
- **Cases** The source-derived planar beam and zero-length cases in `scripts/check_element_responses.py`, and the regular truss in `planar_element_responses`.

## Force beam CBDI response arguments do not select a station

- **Source** `element/forceBeamColumn/ForceBeamColumn2d.cpp:3059–3060` and `element/forceBeamColumn/ForceBeamColumn3d.cpp:3128–3129` create response 112 without setting its station. Their `getResponse` reads `Information::theDouble`, which the matrix constructor in `element/Information.cpp` leaves uninitialized.
- **Effect** `cbdiDisplacements` ignores the supplied station. In fresh processes it can report the displacement at end I. Earlier calls can change the result or produce NaNs. Corotational point displacement is itself unimplemented and returns zeros.
- **Strut** Uses end I for this exact response name. The separately exposed `cbdiDisplacement` command continues to accept a station.
- **Cases** The force beam cases in `beam_geometry_responses` and `scripts/check_element_responses.py`.

## Planar displacement beam inertial force returns the negative Rayleigh force

- **Source** `element/Element.cpp:492–493` subtracts two response references from the dynamic force. `DispBeamColumn2d::getResistingForceIncInertia` and `getResistingForce` both return the class's static `P` buffer, so reading the resisting force overwrites the dynamic force.
- **Effect** The two references to `P` cancel. The resulting vector is the negative Rayleigh damping force, including when acceleration and mass are nonzero.
- **Strut** Computes the negative Rayleigh term for `inertialForce` and `inertialForces`.
- **Case** `beam_damping_responses` checks both aliases after a transient step with nonzero Rayleigh damping and inertia.

## Planar PDelta basic displacement sensitivity returns a one-entry vector

- **Source** `element/dispBeamColumn/DispBeamColumn2d.cpp` response 6 calls the transformation's `getBasicDisplSensitivity`. `PDeltaCrdTransf2d` inherits the one-entry dummy response in `coordTransformation/CrdTransf.cpp`.
- **Effect** Without sensitivity analysis, `dvdh` returns one zero for PDelta and three zeros for Linear and Corotational transformations.
- **Strut** Preserves those query widths. The element recorder allocates three output columns from the original response vector and fills the extra slots with zeros.
- **Case** `beam_geometry_responses` checks the PDelta fallback against the planar Linear response.

## Beam-column sectionX can round a location across the midpoint

- **Source** `ForceBeamColumn2d::setResponse`, `ForceBeamColumn3d::setResponse`, `DispBeamColumn2d::setResponse`, and `DispBeamColumn3d::setResponse` store the `sectionX` coordinate and current minimum distance in `float` while comparing against double-precision integration locations.
- **Effect** Two nearby coordinates can select the same integration point when one is across the midpoint in double precision.
- **Strut** The selector uses the same conversions before comparing the distances.
- **Tests** The planar and spatial fiber fixtures check the `sectionX` query and recorder forms. `beam_section_location_responses` exercises the same selection with custom quadrature and hinge stations in both dimensions.

## Out-of-range planar fiberIndex can crash

- **Source** `FiberSection2d::setResponse` indexes `theMaterials` directly in the `fiberIndex` branch. The `fiber` branch checks the requested index first.
- **Effect** Tcl and OpenSeesPy 3.8.0 can exit with SIGSEGV for a numbered section response such as `section 1 fiberIndex 1000 stress` on a small fiber section.
- **Strut** Returns an empty response for an invalid index.
- **Tests** The beam section inventory probes the invalid index in an isolated process. The `planar_fiber_responses` fixture exercises an in-range index.

## Planar zero-length elements report the remapped rotation direction

- **Source** `element/zeroLength/ZeroLength.cpp` maps direction 3 to 6 for planar models in the multi-material constructor. Response 24 returns the stored direction with one-based indexing.
- **Effect** A planar element created with `-dir 3` reports 6 in its `directions` response.
- **Strut** Returns the same remapped direction from both queries and recorders.
- **Cases** `zeroLength` in `scripts/check_element_responses.py` and the `truss_zero_length_responses` Python fixture cover the direction response.

## Steel01 and Concrete01 retain material energy after reset

- **Source** `material/uniaxial/Steel01.cpp` and `material/uniaxial/Concrete01.cpp` update energy in `commitState` and omit it from `revertToStart`.
- **Effect** A model reset returns the initial strain and stress, and subsequent energy responses include the work from before the reset.
- **Strut** Carries forward those two materials' work totals during a session reset.
- **Cases** Applies to the element and nested material energy responses in the truss and zero-length families.

## Three-dimensional zeroLengthND reads beyond its orientation matrix

- **Source** `element/zeroLength/ZeroLengthND.cpp` builds the deformation transformation by indexing every material component as a row of a 3-by-3 matrix. A six-component material reads three extra rows.
- **Effect** Some force components depend on unrelated memory. Identical runs of the pinned OpenSeesPy model returned third components near −8, near ±10¹²³, and above 10³⁰⁴.
- **Strut** Retains the pinned matrix's in-buffer column wrapping and uses zero for the out-of-buffer entries.
- **Cases** `zeroLengthND3d` reports the full query results. The `zero_length_nd_responses` fixture captures 3D material and basic responses and 2D global forces.

## Truss2 accepts the singular local-force name for a scalar

- **Source** `element/truss/Truss2.cpp` registers `localForce` alongside `axialForce` in `setResponse`.
- **Effect** `localForce` returns one axial force value. `localForces` returns an empty response.
- **Strut** Uses the scalar response for the singular name in queries and recorders and declines the plural name.
- **Cases** `Truss2-2d` and `Truss2-3d` in the query check and the `truss_auxiliary_responses` fixture.

## InertiaTruss accepts `forces` through the domain query only

- **Source** `domain/domain/Domain.cpp::getElementResponse` handles `forces` by calling the element's resisting-force accessor. `element/truss/InertiaTruss.cpp::setResponse` does not register that name.
- **Effect** An `eleResponse` query returns the global resisting-force vector. The Element recorder produces no force columns for the same name.
- **Strut** Uses the domain response for the query and preserves the recorder's time-only output.
- **Cases** `InertiaTruss2d` and `InertiaTruss3d` in the query check and the `inertia_truss_responses` fixture.

### FEAP truss inertial response subtracts Rayleigh damping

`fElement::getResistingForceIncInertia` in `SRC/element/feap/fElement.cpp`
returns the FEAP residual without adding Rayleigh damping. For the massless
`fTruss`, this equals the static resisting force even during a damped transient.
The base `Element::getResponse` then subtracts Rayleigh damping and the static
force when evaluating `inertialForce` and `inertialForces`, giving the negative
damping force. Strut matches these values in the OpenSeesPy 3.8.0 response and
recorder fixture. The pinned Tcl release does not register this FEAP factory.

### Planar zero-length contact inherits inertia subtraction

`ZeroLengthContact2D::getResistingForceIncInertia` in
`SRC/element/zeroLength/ZeroLengthContact2D.cpp` returns the contact residual
without Rayleigh damping. The base `inertialForce` response therefore returns
the negative Rayleigh force. The class also overrides `commitState` without
updating the base committed damping stiffness. Strut matches the transient
`zero_length_contact_2d_responses` fixture with Rayleigh factors applied to the
undeformed contact. A later assignment of committed-stiffness damping after
deformation would need the tangent at assignment time.

## Corotational force beams report zero section displacements

- **Source** The `sectionDisplacements` handlers in `ForceBeamColumn2d::getResponse` and `ForceBeamColumn3d::getResponse` call the point-displacement methods on their coordinate transformation. The implementations in `CorotCrdTransf2d.cpp` and `CorotCrdTransf3d.cpp` are stubs that return zero vectors.
- **Effect** Global section displacements are zero at every integration point even under load. The 3D `local` option also returns zeros.
- **Strut** Returns three zeros per point for these Corotational responses.
- **Cases** The Corotational force beams in `beam_geometry_responses`.

## Bare spatial force beam `sections` response can crash

- **Source** `ForceBeamColumn3d::setResponse` forwards the arguments after `sections` to each section. `SectionForceDeformation::setResponse` reads the first argument without checking for an empty list.
- **Effect** A bare `eleResponse 1 sections` can terminate both pinned Tcl and OpenSeesPy 3.8.0 with SIGSEGV.
- **Strut** Returns an empty result.
- **Case** The `forceBeamColumn3d` response inventory in `scripts/check_element_responses.py`.

## Tcl analysis and Linear algorithm silently ignore trailing words

- **Source** `SRC/tcl/commands.cpp`, `specifyAnalysis`, and `SRC/analysis/algorithm/equiSolnAlgo/Linear.cpp`, `OPS_LinearAlgorithm`.
- **Effect** A command such as `analysis Static # comment` reaches the C++ command with extra arguments because Tcl treats a hash mid-command as an ordinary word. OpenSees accepts the command and ignores those words.
- **Strut** Both staged evaluation and the interactive session accept trailing hash annotations on `analysis` and `algorithm`.
- **Parity** `Ex1a.Canti2D.EQ.modif.tcl` uses this form for the static analysis and its transient Linear algorithm.

## A node recorder can write timestamps for an empty selection

- **Source** `SRC/recorder/NodeRecorder.cpp`, `NodeRecorder::initialize`.
- **Effect** The recorder skips missing node tags and still emits timestamps when the selection contains no valid nodes and the script requests `-time` or `-load`.
- **Strut** The staged recorder skips the empty selection and produces no file.
- **Parity** `OpenSeesSource/EXAMPLES/ExampleScripts/coupledZeroLength.tcl` requests node 4 in a domain containing only nodes 1 and 2.

## Changing Tcl constraint handlers affects the next analysis object

- **Source** `SRC/tcl/commands.cpp`, `specifyConstraintHandler` and `specifyAnalysis`.
- **Effect** OpenSees 3.8.0 Tcl accepts a replacement handler after analysis creation. The existing analysis keeps its original handler, even if the script repeats `analysis Static`. Switching from `analysis Static` to `analysis Transient` creates an analysis with the new handler and warns if the script skipped `wipeAnalysis`.
- **Strut** On 3D rigid-diaphragm models with penalty gravity, live Tcl keeps the gravity handler until the script creates a different analysis. The new analysis can use the prepared Transformation layout and the committed gravity state.
- **Parity** `opensees_example_ex8_genericframe3d_analyze_dynamic_sine_uniform` replaces the gravity handler before creating the transient analysis and querying its eigenvalues.

## Tcl query display precision varies by command

- **Source** `SRC/tcl/commands.cpp`, `getTime`, `nodeDisp`, `eigenAnalysis`, `basicDeformation`, `basicForce`, `sectionForce`, and `sectionDeformation`.
- **Effect** Many queries print 20 decimal places, which can round very small values to zero. Basic queries print eight decimal places and section queries print eight significant digits. `getTime` defaults to six decimal places and accepts an explicit display format.
- **Strut** Tcl result rendering uses the reference field formats when they preserve the value and keeps the full double precision otherwise. `getTime` keeps its default and caller-selected display precision.
- **Parity** `RCFramePushover.tcl` compares the displacement against 15, and the Tcl precision unit test compares scalar and vector results against the pinned executable.

## Open text recorder keeps writing to its original file

- **Source:** `handler/DataFileStream.cpp:155–203` and `:273–289`. The default stream opens once and writes through the same file handle until close.
- **Effect:** Replacing the pathname leaves later rows in the original open file. Truncating that file leaves the stream's offset in place, so the next write can leave a zero-filled gap.
- **Strut:** uses the same open-file semantics for text recorders. Each analysis flushes the open stream, and the solver does not retain past rows for reconstruction. With `-closeOnWrite`, DataFileStream closes after every row and reopens the pathname in append mode, so Strut does the same and the next row goes to the replaced or truncated file. Envelope and XML recorders keep one handle.
- **Tests:** `test_recorder_keeps_open_file_after_path_replacement` covers both replacement and truncation between analysis calls. `test_close_on_write_reopens_path_after_replacement` checks the `-closeOnWrite` case against Strut and OpenSeesPy.

## UmfPack retains the previous sparse structure after a domain change

- **Source** `SRC/system_of_eqn/linearSOE/umfGEN/UmfpackGenLinSOE.cpp:74–128`
  reserves capacity in `Ap` and `Ai` without clearing their previous entries
  before appending the resized system's sparsity pattern.
  `SRC/system_of_eqn/linearSOE/umfGEN/UmfpackGenLinSolver.cpp:109–136` passes
  those arrays to UMFPACK's symbolic analysis.
- **Effect** Pinned Tcl and OpenSeesPy 3.8.0 both complete the initial
  three-truss solve. After each removal that shrinks the system, UMFPACK
  returns `-8` from symbolic analysis, `analyze` returns `-1`, and the loaded
  node keeps its initial displacement of 0.0333333333 instead of reaching
  0.05 and 0.1 in the next two stages. SparseGeneral, FullGeneral and
  BandGeneral pass all stages.
- **Strut** Live one-dimensional truss analyses retain the committed response
  when the original UmfPack structural columns contain rows outside the
  resized system. The other solvers rebuild the reduced equations and solve.
- **Cases** The upstream `verification/SolverDomainChange.tcl` and
  `verification/SolverDomainChange.py` compare the analysis status and loaded
  node displacement at every stage.

## The TripleFrictionPendulumX example has an unstable full run

- **Source** The published driver follows its gravity analysis with a sinusoidal transient stage at `EXAMPLES/ExampleScripts/TripleFrictionPendulumX.tcl:121–191`.
- **Effect** The full run can fail during transient analysis or process teardown. Its exit status is unstable across pinned-reference runs.
- **Strut** Both engines start with domain time 0.01, as in the element parity fixture. The gravity case compares ten load steps. The full case keeps the published time reset and all 6,250 transient steps. The reference process uses zero-filled allocations for the uninitialized slider history. With the unmodified clock, 30 pinned runs stopped at time 20.608 and aborted at teardown on the development host.
- **Cases** `opensees_source_triple_friction_pendulum_x` and `opensees_source_triple_friction_pendulum_x_gravity`.

## The pinned MPI builds fail on the published Mumps examples

- **Source** The examples enter the Mumps solve at
  `EXAMPLES/LargeSP/Example.tcl:72–78`,
  `EXAMPLES/ParallelModelMP/exampleMP.tcl:80–83`,
  `EXAMPLES/ParallelModelMP/exampleSP.tcl:74–76`, and
  `EXAMPLES/SmallSP/Example.tcl:42–45`. The MPI builds register the
  parallel solver at `SRC/tcl/commands.cpp:3568–3576`. The LargeSP stack
  trace reaches METIS through the MUMPS ordering call and reports
  `Unknown CType: -1`.
- **Effect** Pinned OpenSeesMP and OpenSeesSP 3.8.0 abort during ordering
  for LargeSP and segfault during the first solve for SmallSP and
  `exampleSP.tcl` at one and two MPI ranks. For `exampleMP.tcl`, MP
  segfaults at both rank counts and SP reports too few elements to
  partition at two ranks after segfaulting at one rank. The pinned
  serial binary rejects the Mumps system before these solves.
- **MegaTall probe** With the pinned 3.8.0 OpenSeesSP package on Linux,
  eight MPI ranks and one BLAS thread per rank, the grouped
  `megatall_model1_40steps_umfpack` Tcl input with `system Mumps`
  partitioned successfully. Rank 0 then segfaulted on the first gravity
  solve in `MumpsParallelSolver::initializeMumps()`
  (`SRC/system_of_eqn/linearSOE/mumps/MumpsParallelSolver.cpp:75`).
  Both Plain and RCM failed. With RCM, removing all recorders also failed,
  including with `-ICNTL7 0`. The separate DriftRecorder warning comes from
  `SRC/recorder/DriftRecorder.cpp:341,403`. The bundled MUMPS headers
  and the locked shared library disagree on the size of `DMUMPS_STRUC_C`
  (8,360 vs 10,928 bytes). The bundled METIS 4 also exports symbols used
  by METIS 5. [Rebuilding SP](../benchmark/OpenSees/build_sp.sh) with the
  library's own headers and separate METIS symbols let SmallSP and MegaTall
  complete their first solve.
- **Strut** The unchanged example drivers are catalogued without a reference
  baseline. The [MegaTall comparison](../benchmark/README.md#openseessp-on-megatall)
  identifies its custom eight-rank build separately.
- **Cases** `opensees_source_largesp_example`,
  `opensees_source_parallelmodelmp_examplemp`,
  `opensees_source_parallelmodelmp_examplesp`, and
  `opensees_source_smallsp_example`.

## OpenSeesSP can drop transformed nodal mass terms

- **Source** In OpenSees 3.8.0, `SRC/analysis/model/AnalysisModel.cpp:292–359`
  builds equation graph edges from local elements. A rank can own a
  diaphragm's transformed nodal mass without any element coupling the
  retained equations. `SRC/analysis/integrator/TransientIntegrator.cpp:97–105`
  adds nodal tangents, but `SRC/system_of_eqn/linearSOE/mumps/MumpsSOE.cpp:357–378`
  silently skips entries outside the allocated column pattern.
- **Effect** On the first earthquake step of MegaTall, rank 0 had no
  slot coupling node 126's horizontal translation and vertical-axis rotation.
  Summing the seven constrained nodes' mass and damping contributions gave
  `1.04572633566476e11`, matching the missing coefficient within rounding.
  The peak-normalized drift error reached 1.16% over 30 earthquake steps.
- **Strut** No solver changes. The [benchmark patch](../benchmark/OpenSees/sp-nodal-graph.patch)
  adds graph edges for each DOF group's equations before SP allocates the
  matrix. The relative Frobenius difference between one- and eight-rank
  first-step matrices fell from `1.33e-7` to `3.33e-17`.
- **Case** [MegaTall, 40 steps](../benchmark/README.md#openseessp-on-megatall)
  exercises this in the rebuilt eight-rank SP executable.


## The PlaneFrame C++ example assigns supports and loads to a missing pattern

`SRC/modelbuilder/PlaneFrame.cpp:153–172,207–215` creates load pattern 1
and passes pattern 0 when adding the support constraints and nodal loads.
The native builder therefore drops the six supports and two loads in
`EXAMPLES/PlaneFrame/quick.in`. The `source_planeframe_quick_input` case
interprets the published support rows as fixed DOFs and assigns the load
rows to pattern 1. Strut and OpenSeesPy compare all six nodal displacement
vectors and all six member force vectors for this interpretation.

## The Tcl eigen command returns success when ARPACK rejects a standard problem

In OpenSees 3.8.0, `SRC/system_of_eqn/eigenSOE/ArpackSolver.cpp` rejects a standard eigenproblem. `SRC/tcl/commands.cpp` publishes eigenvalues only when the solver succeeds and returns `TCL_OK` after either result. Both `eigen standard 1` and `eigen -standard 1` therefore yield an empty Tcl result with the default solver. An explicit `-symmBandLapack` returns the eigenvalue for the same elastic truss. Strut mirrors this behavior in its interactive Tcl frontend. The upstream 2D and 3D BeamsAndSections sweeps continue to their displacement checks after this query.

## Reliability analyses return success after an undefined implicit gradient

- **Source** `SRC/reliability/analysis/gradient/ImplicitGradient.cpp:90–110` fails when a requested limit-state gradient expression is absent. `SRC/reliability/analysis/designPoint/SearchWithStepSizeAndStepDirection.cpp:274–282` exits the search before recording a completed iteration. `SRC/reliability/analysis/analysis/FORMAnalysis.cpp:157–182` still writes the analysis report.
- **Effect** The published portal-frame model completes its initial structural analysis. FORM then reports no convergence, zero completed evaluations, and a reliability index of zero. FOSM similarly leaves an empty output file when it cannot compute the implicit gradients.
- **Strut** Both reliability frontends use the initial point and preserve the reported failure for undefined gradient expressions.
- **Cases** `opensees_source_reliability_portalframe`, `source_reliability_portalframe`, `opensees_source_reliability_industrialframe`, `opensees_source_reliability_steelframe_bundled_helper`, and the Tcl FOSM phase of `opensees_source_reliability_truss2`.

The search constructor initializes the evaluation count and leaves `Glast` uninitialized. The early return at lines 276–281 skips its assignment at line 316, and `FORMAnalysis.cpp:179,251` still reads and prints it. Pinned Python portal-frame reports included `0` and `1.2095e-312`, which decode to IEEE-754 binary64 values `0x0000000000000000` and `0x00000038ff8bdf7f` when the printed strings are parsed. The Python oracle compares every other report field and ignores this one only when both reports show nonconvergence with zero completed steps and evaluations.

## Importance sampling uses only the last product for response correlations

In `SRC/reliability/analysis/analysis/ImportanceSamplingAnalysis.cpp:420–429`,
each sample overwrites the cross product between two limit-state responses.
The covariance calculation combines this last product with the sums over all
samples and can report a correlation outside the interval from −1 to 1. Strut
uses the same product in its response-statistics report. The upstream CalRel
manual example 7 and Madsen example 5.9 exercise multiple limit states.

## Tcl wipe ignores trailing words

- **Source** `SRC/tcl/commands.cpp:1425–1487`, `wipeModel`.
- **Effect** A `#` following `wipe` without a command separator becomes an
  argument, and OpenSees still clears the domain.
- **Strut** Clears the domain when trailing words are present.
- **Cases** `opensees_source_regression_my0a` and
  `opensees_source_regression_my0b` end with `wipe  #flush output stream`.

## A radial return can leave an Attalla section outside its yield surface

In `SRC/material/yieldSurface/yieldSurfaceBC/YieldSurface_BC2D.cpp:869–874`, `setToSurface` applies the interpolation fraction to the original force increment. The interpolation routine can compute that fraction from a different starting point when the Attalla axial cap triggers a radial return. The resulting force can lie outside the surface. When the next trial also lies outside, `SRC/material/section/yieldSurface/YieldSurfaceSection2d.cpp:133–146` warns and continues using the previous active force and gradient. Strut retains those trial values and applies the interpolation fraction to the original increment. The Attalla2D combined-reversal test exercises this path with a commit every third strain.

## Force-based planar beams continue after a singular flexibility solve

- **Source** `SRC/element/forceBeamColumn/ForceBeamColumn2d.cpp:1527–1542` continues its compatibility iteration after `f.Solve(I, kvTrial)` fails. `SRC/matrix/Matrix.cpp:516–554` copies the right-hand side into the output before calling LAPACK. `SRC/material/section/SectionForceDeformation.cpp:576–597` also returns the inversion output for a singular section tangent.
- **Effect** An entirely plastic fiber section contributes zero flexibility. A singular element flexibility solve leaves identity in the trial stiffness. The industrial frame's design-point predictor completes despite singular solves. Its first Newton correction then fails.
- **Strut** Retains zero flexibility for an entirely plastic fiber section and uses the identity when the ordinary planar fiber beam compatibility solve encounters singular element flexibility.
- **Case** `opensees_source_reliability_industrialframe`.

## RockingBC keeps its element clock when Tcl resets domain time

- **Source** `SRC/element/RockingBC/RockingBC.cpp:551–552,738–741,1051–1065` stores the element time at commit and computes elapsed time from that value during an update.
- **Effect** The published Free example resets domain time after pushover. Its first transient step has negative elapsed element time and uses zero stiffness damping. Later transient steps use the elapsed time from the preceding commit. A backward time jump after a transient commit returns an update error.
- **Strut** Computes contact damping from the element's committed time and preserves the first-transient-step behavior.
- **Tests** `opensees_source_rocking_bc` compares the transition from pushover to free vibration, including the first transient force row.

## RockingBC pushover forces depend on the OpenBLAS kernel at the yield boundary

- **Source** `SRC/element/RockingBC/RockingBC.cpp:3646–3669` chooses the edge derivative by comparing the computed width with the yield threshold. `SRC/analysis/handler/TransformationConstraintHandler.cpp:460–477` updates the element while applying constraints, before the displacement-control predictor uses its tangent.
- **Effect** In the published free-rocking example, moving the accepted edge width by one representable value at yield changed the normal-force derivative from 0.27020 to 0.01394 while changing the force integral by less than 3.1e-20. The resulting Newton corrections affect recorded static forces. Two runs apiece on the Haswell and Cooperlake OpenBLAS kernels were byte-identical within each pair. Between kernels, 18 reaction entries and 49 entries in each of the two force files exceeded the existing tolerances, with a maximum absolute difference of 6.33e-4.
- **Strut** The Linux parity harness selects Haswell for the pinned reference. It checks the force histories against that reference at the same tolerances as before. The harness also runs Strut against the pinned reference's OpenBLAS build because system OpenBLAS 0.3.32 and 0.3.34 can produce different decisions at the same yield boundary. CI installs Ubuntu's baseline `amd64` `libumfpack6` because the `amd64v3` build, loaded by Strut for these solves, moves the same decision.
- **Cases** `opensees_source_rocking_bc` covers gravity, pushover and the first 0.02 seconds of free vibration on pull requests. `opensees_source_rocking_bc_full` runs the original 9.24-second history in the full suite.
- **Full-duration comparison** Factoring common terms out of the sliding derivatives changed the contact Jacobian by a few rounding units during the first impact. Slip first differed at 0.773115645 s. The force error exceeded tolerance at 2.15256 s and the adaptive time grids diverged at 3.43229 s. Evaluating the derivatives in the order used by `RockingBC::sL_Q_t_calc` restored agreement. With the Haswell reference and matching numerical libraries, all 1,131,476 accepted dynamic steps aligned. Six histories and all four final distributions matched numerically. The maximum reaction difference was 4.93e-11 over 1,131,689 recorder rows.
- **Kernel control** Repeating the full run with only the OpenSees BLAS kernel changed from Haswell to Cooperlake produced 70 additional dynamic rows. Its time grid first diverged from Haswell at the same impact. At the last common physical time, linear interpolation gave a maximum absolute center-displacement component difference of 2.79e-6 between the two reference runs. The registered test keeps the existing step and force tolerances.

## MegaTall SparseSYM accepts a step with a large residual

- **Source** `SRC/system_of_eqn/linearSOE/sparseSYM/SymSparseLinSolver.cpp:92–129`
  factors, solves and reorders the correction. In
  `SRC/analysis/algorithm/equiSolnAlgo/NewtonLineSearch.cpp:130–174` the
  integrator updates the model and forms the unbalance before the final
  test. `SRC/convergenceTest/CTestNormDispIncr.cpp:136–174` accepts on the
  norm of the correction and only reports the residual. This criterion
  works as written. The cause of the solver-dependent discrepancy is open.
- **Effect** Pinned Tcl 3.8.0 with SparseSYM, RCM and `NormDispIncr 0.05 10`
  accepted earthquake step 413 (8.26 s) in one iteration. The correction
  norm was 0.03361 and the reported `Norm deltaR` was 7.88e9. Changing
  only the system in both stages to UmfPack gave two iterations and
  `Norm deltaR` of 5.31e4. At step 449 the SparseSYM roof displacement
  was +257 mm, compared with −214 mm for tight UmfPack and Mumps.
- **Control** All three recorder files were byte-identical through step
  412 on a replay with `test NormDispIncr 0.001 10 1` at step 413 only.
  The first correction and residual norms repeated, then the next two
  corrections had norms 0.30249 and 0.00014128. With the original test
  restored at step 414, the roof error at step 450 was 0.021 mm, down
  from 490 mm. This replay ended at 450.
- **Strut** With the SparseSYM and RCM input, the eight-thread CPU run
  agrees with UmfPack + Plain at the same tolerance to 0.00012 ppm of
  each group's peak through 1,000 steps. It does not exhibit the jump.
- **Case** Manual [MegaTall history comparison and replay](research/megatall-benchmark.md#what-happened-at-step-413)
  on the reconstructed Model 1 with grouped recorders. The 30-step parity
  test ends before this event. No automated parity case was changed.

## Megatall eigenvalues depend on the linear solver before gravity

- **Source** `system_of_eqn/eigenSOE/ArpackSolver.cpp:253–278` uses the active linear system for the inverse operations. The SparseSYM solve is in `system_of_eqn/linearSOE/sparseSYM/SymSparseLinSolver.cpp:69–124`. The numerical cause of the discrepancy is unconfirmed.
- **Effect** On the Megatall GUI model, pinned Tcl 3.8.0 returns three negative eigenvalues (approximately −25.19, −9.98 and −4.46) for `eigen 6` before gravity with `system SparseSYM`. Changing only the system to `UmfPack` gives six positive values (0.585428, 0.590960, 4.190463, 4.246991, 4.609064 and 18.703628).
- **Strut** The sparse generalized modal solve agrees with the UmfPack reference to within 1e-8 relative error on all six modes. It does not reproduce the SparseSYM result. This comparison covers the initial tangent only.
- **Case** Manual comparison on the model generated by `scripts.megatall_gui` with eight transient steps. Replace the first gravity analysis command and everything following it with `puts [eigen 6]`. No automated parity case was disabled or changed.

### Missing thermal histories can crash the Tcl driver

- **Source** In `SRC/domain/pattern/PathTimeSeriesThermal.cpp:60–79`, the file constructor warns when opening the history fails and leaves the path unset. At lines 259–263, `getFactors` returns `0.0` from a function returning a vector reference when the path is null.
- **Effect** Gallery thermal Example 4 reaches gravity, warns about the missing beam and column temperature histories, then exits with SIGSEGV on the pinned Linux Tcl 3.8.0 build.
- **Strut** The reference check requires the missing beam history diagnostic and an incomplete run. No numerical comparison is possible without the three histories.
- **Case** `gallery_thermalexamples_thermalexample4_files_example4`.

## A wide-flange beam parameter named b activates two properties

- **Source** `SRC/material/section/FiberSection2d.cpp:1264–1274` forwards an unscoped parameter to each fiber material and the section integration. `SRC/material/uniaxial/Steel01.cpp:601–604` registers `b` as a hardening ratio. `SRC/material/section/integration/WideFlangeSectionIntegration.cpp:457–459` also registers it as flange width.
- **Effect** A force beam using a Steel01 wide-flange section can report the flange width as the initial value of `b`. Its sensitivity includes the effects of both the material hardening ratio and flange width. The pinned Tcl executable and Python wheel both return 11.04 for an example with hardening ratio 0.01 and flange width 11.04.
- **Strut** Binds both properties for `b` and uses the flange width as the reported parameter value.
- **Tests** `doc_steelframesensitivity2d_v1` checks the load factor sensitivity after each displacement increment.

## DisplacementControl can take its reference force from a frozen pattern

- **Source** `SRC/domain/pattern/LoadPattern.cpp:282–295,405–433` keeps the frozen load factor when a nodal load is added. `SRC/analysis/integrator/DisplacementControl.cpp:514–524` applies the domain loads at the current time plus one and takes the resulting residual as the reference vector.
- **Effect** A load added to a frozen pattern can yield a nonzero reference vector. The displacement constraint then drives the response and advances the pseudo-time while each physical load remains at the frozen factor. With a single stiffness of 10, a unit frozen load, and displacement increments of 0.1, the pinned wheel returns pseudo-times 1, 3, 6, and 10 while applying a nodal load of 1 throughout.
- **Strut** Adds the nodal load at the frozen factor and computes the displacement-control reference from the updated residual.
- **Tests** `test_displacement_control_after_adding_load_to_frozen_pattern` checks the one-element case. `doc_steelframesensitivity2d_v1` adds the pushover forces after freezing its empty gravity pattern.

## DisplacementControl stores nodal sensitivity before correcting the load gradient

- **Source** `SRC/analysis/integrator/DisplacementControl.cpp:902–909,1089–1119` forms a sensitivity residual using the previous load-factor gradient. It solves the final nodal sensitivity with that same residual after computing the new gradient.
- **Effect** The nodal sensitivity can contain a nonzero component at the displacement-control DOF. The saved load-factor sensitivity and nodal sensitivity therefore use different values for the current load-factor gradient.
- **Strut** Commits the nodal and material histories using the original residual and returns the corrected load-factor gradient.
- **Tests** `doc_steelframesensitivity2d_v1` exercises the load-factor gradient and its effect on the later material history.

## Transformation updates elements twice at the Newmark predictor

- **Source** `SRC/analysis/handler/TransformationConstraintHandler.cpp:460–479` updates transformed elements when applying the constraints. `SRC/analysis/model/AnalysisModel.cpp:591–613` then updates all elements at the same predictor displacement.
- **Effect** PM4Sand can carry moduli from the first trial into the second, so the same predictor strain can produce a different stress on the second evaluation. The cyclic calibration first shows the effect in the committed stress at analysis time 153.
- **Strut** Runs the initial transformed-element material trial before evaluating the Newmark predictor for stabilized displacement-pressure quadrilaterals with PM4Sand.
- **Case** `doc_pm4sand_cyc_cal` exercises both trial evaluations during cyclic loading.


## SparseGeneral retains the elimination tree when its equations shrink

- **Source** `SRC/system_of_eqn/linearSOE/sparseGEN/SuperLU.cpp:253–260,281–332` sets `SamePattern` after factorization and resets `DOFACT` after preprocessing a resized system. `OTHER/SuperLU_5.1.1/SRC/sp_preorder.c:92–187` reuses the previous tree and skips its postorder when called with `SamePattern`.
- **Effect** At the second excavation lift, OpenSees retains the first lift's elimination tree after the system shrinks from 986 to 963 equations. The first linear solution after the shrink has a componentwise relative residual of 0.07036. Fresh symbolic ordering for the same matrix and right-hand side reduces this residual to 1.88e-9 and changes one correction component by 0.4484.
- **Strut** By default Strut constructs a fresh tree when dimensions change. `STRUT_SUPERLU_REUSE_TREE=1` permits retention across native static LoadControl stages for the same SparseGeneral system when each parent in the retained prefix follows its child and lies within the smaller system. The parity harness sets the option with the pinned SuperLU library to reproduce the reference result. A new `system` or `wipeAnalysis` starts a fresh tree.
- **Cases** `opensees_example_excavation` checks all ten excavation lifts. `test_superlu_retains_valid_elimination_tree_after_shrink` checks the default ordering, parity retention and fallback for an out-of-range parent.

## Discarded uniaxial trials can change the response after a commit

The [independent material sweep](verification-mechanics.md#discarded-trials)
uses the Tcl uniaxial tester with commit interval two. Both inputs start with
the same zero trial and zero commit. The two arms have identical accepted
strains, but the first arm tries a larger excursion before each commit.
Strut and pinned Tcl both return different stress or tangent values between
arms for the families below. No compatibility behavior has been changed.

These are candidates for investigation. The property assumes replacement of a
trial at a fixed committed state. It does not assume an explicit
`revertToLastCommit` call between trials. In particular, an incremental spring
that treats every trial as a physical substep can violate this property by
design. The named parity cases exercise these materials, and the independent
sweep supplies the paired histories.

| Family | Source under `material/uniaxial/` | Observed effect and parity case |
| --- | --- | --- |
| SteelFractureDI | `SteelFractureDI.cpp:177–217,494–567` | Stress and tangent change after replacement. The exact internal variable responsible remains unresolved. `strut_parity_material_steel_fracture_di` |
| HyperbolicGapMaterial | `HyperbolicGapMaterial.cpp:134–156,180–241` | A trial updates the minimum used for unloading. Replacement can change whether the final gap is open. `strut_parity_material_hyperbolic_gap` |
| ECC01 | `ECC01.cpp:131–158,671–708` | Trial extrema can survive a smaller replacement and change the branch. `strut_parity_material_ecc01` |
| SelfCentering | `SelfCenteringMaterial.cpp:122–159,272–316` | The returned slope can switch between the initial and activated stiffness. `strut_parity_material_self_centering` |
| QzSimple1 and QzSimple2 | `PY/QzSimple1.cpp:374–417,553–596` and `PY/QzSimple2.cpp:375–418,549–592` | The increment uses the current trial displacement. Different trial substeps change the subsequent force. `strut_parity_geo_qzsimple1_cyclic` and `strut_parity_geo_qzsimple2_cyclic` |
| PySimple2 | `PY/PySimple2.cpp:378–421,557–602` | The increment similarly starts at the current trial displacement. Both force and stiffness can change. `strut_parity_material_py_simple2` |

The same sweep reproduces the existing entries for [Hardening](#hardening-can-commit-plastic-history-from-a-rejected-trial),
[OriginCentered](#origincentered-commits-extrema-from-rejected-trials) and
[FRPConfinedConcrete02](#frpconfinedconcrete02-updates-rollback-history-during-trial-evaluation).
