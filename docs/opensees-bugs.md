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

## Commands the pinned binary rejects or crashes on

Strut does not implement these. The converter reports them as unsupported.

- **`TripleFrictionPendulumX`:** crashes the pinned 3.8.0 binary.
- **`elastomericBearingUFRP` (2D):** the factory rejects its documented argument list at `-P`.
- **`MinUnbalDispNorm dlambda1 -det`:** without the full positional adaptive arguments, this can segfault. The converter requires the full form before `-det`.
- **`ArcLength`/`ArcLength1`:** the Tcl parser accepts only `s alpha` and rejects the determinant and adaptive options.
- **`DistributedDisplacementControl`, `ParallelDisplacementControl`, `LoadPath`:** rejected by the single-process executable.
- **`TensionOnly`:** registered only for Python. The Tcl interpreter rejects it, so Strut tests it against hand-derived strain histories.
- **`Joint2D` with the Penalty handler:** both fixed-center cyclic Joint2D models crashed in the pinned binary. The parity cases use Transformation.
- **`beamIntegration Chebyshev` and `beamIntegration Simpson`:** the pinned Tcl dispatcher rejects these rule names. The newer interpreter API registers both.

## Adding an entry

When parity work turns up OpenSees behavior that looks wrong, match it in Strut anyway unless it crashes or cannot be matched. Then add an entry here with the source location, the effect, what Strut does, and the affected cases. Keep the full measurements in the case's `disabled_reason` and refer to the case from here.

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
