# Possible OpenSees bugs

Strut matches the pinned OpenSees 3.8.0 behavior, including behavior that looks wrong, so step parity stays a usable check. This file is the one place to record that behavior. Line numbers refer to the source in `docs/agent-reference/OpenSees/SRC/`.

Each entry gives the source location, the effect, what Strut does, and where it shows up in tests. "Reproduced" means Strut copies the behavior. "Disabled" means the parity case is switched off and its `disabled_reason` has the measured difference.

## The Python Drift recorder misreads the Tcl argument form

- **Source:** `recorder/DriftRecorder.cpp:102–152`. The factory tests some
  option names with `strcmp(...) < 0` or a nonzero `strcmp(...)` result.
- **Effect:** OpenSeesPy 3.8.0.0 rejects the examples' valid Tcl recorder
  arguments with `WARNING: failed to get dof`.
- **Strut:** The Tcl front end supports the Tcl argument form. The Python
  benchmark ports exercise the other node and element recorders.
- **Cases:** The OpenSeesPy ports of Examples 5–8 omit the Drift file.

## Python wipe retains the last model dimensions

- **Source:** `interpreter/OpenSeesCommands.cpp:970–1010` clears the domain and
  analysis but leaves `ndm` and `ndf` on `OpenSeesCommands`. The dimension
  queries use those fields at `interpreter/OpenSeesOutputCommands.cpp:2008–2082`.
  `domain/node/Node.cpp:66–80` uses the same fields when creating a node.
- **Effect:** A fresh process reports `[0]` for both dimensions and rejects
  `node()` before `model()`. After `wipe()`, the dimensions from the last
  model are still visible, and `node()` can use them to create a node in the
  newly empty domain. Domain time resets to zero.
- **Strut:** The Python front end restores the previous dimensions after
  clearing the domain.
- **Tests:** OpenSeesPy `query_helpers` captures creation after a wipe.
  `malformed_calls` captures the fresh-process error.

## Python whitespace trimming can return a dangling pointer

- **Source:** `interpreter/PythonModule.cpp:108–128` takes the UTF-8 pointer
  from a temporary Unicode substring and decrements its reference count before
  returning the pointer.
- **Effect:** A command with surrounding whitespace can read freed storage
  while matching the trimmed name or option.
- **Strut:** The Python front end copies strings into owned values and trims
  the copies when the command reads them.
- **Tests:** The Python argument-conversion test accepts a whitespace-padded
  `Path` time-series type. The parity corpus uses unpadded type names.

## eleForce accepts a component one past the end of the force vector

- **Source:** `interpreter/OpenSeesOutputCommands.cpp:1170–1183` compares the
  zero-based component to the vector size using a strict inequality.
- **Effect:** Asking for the one-based component `size + 1` can read past the
  vector.
- **Strut:** The session rejects components greater than the vector size.
- **Tests:** The Python query unit test checks the rejection. The
  `elastic_truss` parity case queries the full vector.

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
- **Strut:** transposes the transformation for the initial-stiffness matrix and uses the current-frame transformation for the residual and tangent.
- **Tests:** `strut_parity_elem_shell_nldkgq_nonlinear` exercises cyclic loading followed by Newmark response with `betaKinit` damping.

## PressureDependMultiYield02 has no zero-increment guard on load reversal

- **Source:** `material/nD/soil/PressureDependMultiYield02.cpp:830–836` and `:2085–2097`.
- **Effect:** with a zero strain increment, such as a hold step, roundoff around 1e-16 can make `(trialStress - currentStress)` look like a load reversal. That resets the active yield surface to the elastic one. The result depends on roundoff. Perturbing the loads by one ULP, or switching between RCM and Plain numbering, changes the OpenSees path.
- **Strut:** reprojects stress and tests for reversal before checking for a zero increment. When the reconstructed stress lies on the unloading side, the trial surface resets to zero even though the committed strain is unchanged.
- **Tests:** the material-point regression replays a stationary Gauss point from `strut_parity_pdmy02_quad9up_compliant_column` and checks its stage-entry tangent. The column uses a tighter Newton convergence test through plastic gravity and shaking because roundoff can still change the Newton path among integration points. The strict `strut_parity_geo_pdmy02_column_plastic_gravity` case also exercises stage entry. BandGeneral uses eight logical lanes for the reduction so the stress carried into the reversal test is independent of the CPU SIMD width. The `strut_parity_geo_pdmy02_plastic_hold_bifurcation` and `strut_parity_geo_pdmy02_single_brick` cases compare the global response after the hold and strictly replay the recorded OpenSees integration-point stress on its prescribed nodal displacement history.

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

## Tcl spells Newton–Cotes beam integration `NewtoCotes`

- **Source:** `modelbuilder/tcl/TclModelBuilder.cpp:1466–1467`, compared with
  `interpreter/OpenSeesBeamIntegrationCommands.cpp:87`.
- **Effect:** The pinned Tcl interpreter accepts `NewtoCotes` and rejects
  `NewtonCotes`. The interpreter API registers the latter spelling.
- **Strut:** The Tcl converter maps `NewtoCotes` to the canonical JSON
  rule `NewtonCotes`. The Tcl exporter emits `NewtoCotes`.
- **Tests:** `strut_parity_elem_mixed_beam_column_newton_cotes`.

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
- **Tests:** The native Tcl tagged integration oracle checks the one-point form. The enabled `strut_parity_elem_mixed_beam_column_mid_distance` case uses multiple points.

## MixedBeamColumn3d uses different sections for torsion force and stiffness

- **Source:** `element/mixedBeamColumn/MixedBeamColumn3d.cpp:988–999` and
  `:1067–1090`.
- **Effect:** The update reads torsion force from the first section and
  leaves the torsional tangent taken from the last section.
- **Strut:** Uses each section's torsional rigidity at the corresponding
  point in the update and reports its own force in section recorders.
- **Tests:** `strut_parity_elem_mixed_beam_column_nonuniform_3d`.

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
- **Strut:** The recorder uses converged panel stresses until the reaction calculation refreshes them. A nonlinear transient read before that refresh uses the reference's inertia projection and Rayleigh terms. The first reaction recorder refreshes the wall response and invalidates the affected entries in the step's element-force cache, so later ordinary and envelope recorders see the refreshed response.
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
- **Tests:** The native Tcl connectivity oracle covers a lone trailing token. The enabled `strut_parity_geo_sspquadup_cyclic` case supplies all six optional values.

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

## The 3D viscous PML has inconsistent geometry and history calculations

- **Source:** `element/PML/PML3DVISCOUS.cpp:306–327,440,515–522,914–919,940–946,1094–1107` and `element/PML/pml_3d.f:105–110,137–141`.
- **Effect:** Box classification uses a zero element center. The second-integral trial coefficient truncates to an integer, while the tangent uses the original coefficient. Commit stores the first displacement integral and leaves the committed second integral zero. The Fortran routine initializes a 27-point quadrature rule and reads additional unwritten slots when the exponent is at least three.
- **Strut:** uses the zero center for Box, reproduces the truncated history coefficient and the missing second-integral commit, and uses the 27 initialized points.
- **Tests:** `strut_parity_geo_pml3d_drucker_prager_cyclic` uses all three stretch directions at exponent two and activates both integral terms.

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

## zeroLengthContactASDimplex returns a padded planar IMPL-EX force

- **Source:** `element/zeroLength/ZeroLengthContactASDimplex.cpp:690–698,817–824`.
- **Effect:** The planar `localForceImplex` response allocates a three-entry vector and fills the first two entries.
- **Strut:** Emits the two planar components followed by zero.
- **Tests:** `strut_parity_elem_zero_length_contact_asdimplex_implex` compares the padded predictor and the corrected local force.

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

- **`TripleFrictionPendulumX`:** crashes the pinned 3.8.0 binary.
- **`elastomericBearingUFRP` (2D):** the factory rejects its documented argument list at `-P`.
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

- `RambergOsgoodSteel` (also `RambergOsgood`) was withdrawn in May 2024 because it gave unreliable results. The factory returns null in `SRC/material/uniaxial/RambergOsgoodSteel.cpp:51–63`.
- `fTruss` is a FEAP interface demo gated by `OPSDEF_ELEMENT_FEAP` in `SRC/element/TclElementCommands.cpp:1824–1832`.
- `PlaneStressUserMaterial` needs the restricted PSUMAT source. Public builds use the stub in `SRC/material/nD/PlaneStressUserMaterial.cpp:38–58`.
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

## SteelMP retains the previous trial response at the committed strain

- **Source:** `material/uniaxial/SteelMP.cpp:132–157` and `:159–188`.
- **Effect:** When the strain increment is at most machine epsilon, the trial call restores committed history but leaves stress and tangent from the previous trial. The Tcl factory at lines 68–78 also ignores one or two trailing optional arguments before switching to a five-number read.
- **Strut:** reproduces both behaviors.
- **Tests:** `strut_parity_material_steel_mp` covers the cyclic constitutive path.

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

## CatenaryCable mass by integration falls back to lumped mass

`element/catenaryCable/CatenaryCable.cpp:1251–1266,1295–1299` dispatches
`massType 1` to a stub that prints a diagnostic and calls the lumped-mass
routine. Strut uses the same lumped mass based on the unstretched cable
length. The `strut_parity_elem_catenary_cable_transient_mass` case checks
the effect on displacement, reaction and resisting force during transient
nodal loading.

## Viscous material stress ignores the minimum-velocity floor

- **Source:** `material/uniaxial/ViscousMaterial.cpp`, `getStress()` computes a floor-limited magnitude, then overwrites it with `C*pow(absRate, Alpha)`. The separate damping tangent still uses the floor.
- **Effect:** the reported material force can fall below the floor-limited magnitude, including at zero velocity for a positive exponent.
- **Strut:** the supported linear Viscous material reports the signed relative velocity times its coefficient, including zero at rest.
- **Tests:** `strut_parity_pm4sand_quadup_column_shaking` records the dashpot force through consolidation and base shaking.

## Transformation support motions added after an eigen analysis

- **Source** `SRC/analysis/handler/TransformationConstraintHandler.cpp` enumerates domain and load-pattern SP constraints together. `SRC/analysis/dof_grp/TransformationDOF_Group.cpp`, in `addSP_Constraint`, stores one SP pointer per DOF. `SRC/domain/constraints/ImposedMotionSP.cpp`, in `applyConstraint`, writes nodal velocity and acceleration and leaves displacement application to the handler.
- **Effect** Ex7's multiple-support script fixes its support DOFs, initializes the transient analysis with `eigen`, and adds imposed motions to those DOFs afterward. The pinned Tcl run keeps the support displacement zero at the first transient step. Adding the motion before initializing the handler yields a nonzero prescribed support displacement instead.
- **Strut** retains the pre-motion eigen command in the staged data and emits it before the support pattern in generated Tcl. The solver retains the original fixed-displacement treatment for this case.
- **Cases** `opensees_example_ex7_frame3d_analyze_dynamic_eq_multiplesupport`. The original and generated Tcl histories pass the harness's parser check with the initialization order preserved.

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

## MultiYieldSurfaceClay ignores the optional factory arguments

- **Source** `material/nD/soil/MultiYieldSurfaceClay.cpp:69–127`.
- **Effect** The factory reads six values and supplies defaults for friction angle, reference pressure, pressure dependence and yield-surface count regardless of the optional argument text.
- **Strut** Native Tcl accepts omitted options and explicit defaults. Other forms fall back while the Python converter still interprets the optional values.
- **Tests** `strut_parity_geo_multi_yield_surface_clay_quad` supplies explicit defaults.

## SteelMP silently ignores partial optional argument lists

- **Source** `material/uniaxial/SteelMP.cpp:38–86`.
- **Effect** Supplying one or two of the five optional values leaves all defaults in effect. Supplying three or four values reaches the five-value read and fails.
- **Strut** The native Tcl parser follows the same argument-count behavior.
- **Tests** The native Tcl SteelMP typed-input test covers default, partial, and complete optional arguments. The enabled `strut_parity_material_steel_mp` case uses the complete form.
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

Strut accepts the aliases and records the deformation. The
`opensees_example_ex1a_canti2d_eq` and `opensees_example_ex1a_canti2d_push`
manifests exclude `Data/DCol.out` from parity. Their other recorder outputs
still compare against OpenSees.

## The Python integer reader admits floats at its type check

- **Source** `interpreter/PythonModule.cpp:137–155` calls `PyLong_AsLong` on
  objects that pass a type check for integers, floats, or booleans, then
  stores the result in a C `int`.
- **Effect** A Python float fails the conversion even when it represents an
  integer. A Python integer that fits in C `long` is narrowed to C `int`
  without a separate range check.
- **Strut** `ValueArgs.integer` rejects floats and narrows boxed integers
  through `Int32` on the supported target.
- **Tests** The Tcl parity cases use the Tcl numeric reader. The Tcl-free
  argument smoke check exercises both float rejection and integer narrowing.

## OpenSeesPy elastic 2D beam `deformations` recorder

- `element/elasticBeamColumn/ElasticBeam2d.cpp:1504–1531`, in
  `ElasticBeam2d::setResponse`, checks `deformatons` (missing the
  second “i”) beside the valid `basicDeformations` and `basicDeformation` aliases.
- The published elastic portal and cantilever earthquake examples request
  `deformations`. With `-time`, the recorder writes time alone.
- Strut's Python frontend suppresses those elastic 2D beam response
  columns and retains the time column.
- The `doc_example1b` and `doc_example2a` cases capture the time-only files.

## OpenSeesPy silently ignores KrylovNewton's standalone `-initial`

- `interpreter/OpenSeesCommands.cpp:2563–2605`, in `OPS_KrylovNewton`,
  consumes unknown option tokens without a diagnostic.
- `algorithm('KrylovNewton', '-initial')` keeps the default current tangents.
  The recognized options are `-iterate initial` and `-increment initial`.
- Strut's Python frontend ignores the standalone `-initial` token and
  preserves the other arguments.
- The `doc_example3b` case exercises the standalone flag on its pushover retry.

## OpenSeesPy Drift recorder misparses the node and direction flags

- `recorder/DriftRecorder.cpp:103–140` tests the node flags with
  `strcmp(...) < 0` and the DOF and perpendicular direction flags with
  nonzero comparisons. The `-jNode` branch also indexes its list using the
  size of the i-node list. The Tcl parser in
  `recorder/TclRecorderCommands.cpp:1580–1632` recognizes the flags by equality.
- A model with vertical separation along z can fail to initialize the
  Python recorder, which leaves no drift file. This reproduces with the
  pinned wheel even when both nodes and the requested DOF are valid.
- The Python generator records both nodal displacements at 17 significant
  digits and applies the drift formula from `DriftRecorder::record` after
  flushing recorders. Strut's native Tcl and Python Drift commands retain
  their own recorder implementation.
- The generated megatall smoke case and both 40-step variants exercise
  drift in the third coordinate direction.

## OpenSeesPy NewtonLineSearch dereferences a null option for a bare number

- The pinned Tcl parser in `tcl/commands.cpp:4154–4224` skips an unrecognized
  word, including a positional tolerance. Its default line-search tolerance
  is 0.8. The wheel's `OPS_NewtonLineSearch` in
  `interpreter/OpenSeesCommands.cpp:2864–2935` calls `strcmp` on the result
  of `OPS_GetString` without checking for null. The Python argument reader in
  `interpreter/PythonModule.cpp:233–252` returns null for a numeric object.
- The Python generator omits the legacy bare number to preserve the pinned
  Tcl parser's effective tolerance. The legacy Tcl generator retains the
  original argument. The 40-step megatall transient chain contains positional
  tolerances of 0.75 and 0.8.

## OpenSeesPy drops a transient integrator set during static analysis

- `interpreter/OpenSeesCommands.cpp:511–519` deletes a transient integrator
  requested while a static analysis is active. A subsequent
  `analysis('Transient')` can then supply Newmark's default 0.5 and 0.25,
  losing the configured coefficients. `setHandler` at lines 430–439 also
  refuses to replace the handler while an analysis exists.
- Generated Python scripts call `wipeAnalysis` between stages that set up
  independent analyses. Domain state and frozen loads persist. Stages marked
  to resume the integrator retain it.
- The megatall smoke case exposes the warning. Both 40-step variants request
  Newmark 0.55 and 0.2765625 after gravity.
