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
