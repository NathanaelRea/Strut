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

## InitialStateAnalysis off leaves an active Newmark integrator's history intact

- **Source:** `domain/domain/Domain.cpp:2214–2244` and `analysis/integrator/Newmark.cpp:211–251`.
- **Effect:** The domain reverts its nodes and elements, but Newmark keeps its own displacement, velocity, and acceleration vectors. A continuing transient analysis and a new analysis after `wipeAnalysis` therefore use different predictor histories.
- **Strut:** The reset captures the SSPquadUP wrapper offset and restarts element history. It preserves Newmark's kinematic vectors when the imported Tcl script continues the active integrator.
- **Tests:** `strut_parity_geo_liq_springs_sspquadup_wrapper_higher_order` continues Newmark after reset. `strut_parity_geo_liq_springs_sspquadup_wrapper_restart` recreates it. Both compare attached spring trajectories, effective stress, and pore pressure.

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

Strut does not implement these. The converter reports them as unsupported.

- **`TripleFrictionPendulumX`:** crashes the pinned 3.8.0 binary.
- **`elastomericBearingUFRP` (2D):** the factory rejects its documented argument list at `-P`.
- **`MinUnbalDispNorm dlambda1 -det`:** without the full positional adaptive arguments, this can segfault. The converter requires the full form before `-det`.
- **`ArcLength`/`ArcLength1`:** the Tcl parser accepts only `s alpha` and rejects the determinant and adaptive options.
- **`DistributedDisplacementControl`, `ParallelDisplacementControl`, `LoadPath`:** rejected by the single-process executable.
- **`TensionOnly`:** registered only for Python. The Tcl interpreter rejects it, so Strut tests it against hand-derived strain histories.

## Adding an entry

When parity work turns up OpenSees behavior that looks wrong, match it in Strut anyway unless it crashes or cannot be matched. Then add an entry here with the source location, the effect, what Strut does, and the affected cases. Keep the full measurements in the case's `disabled_reason` and refer to the case from here.
