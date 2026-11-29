# Strut Harness

This document describes the parity and benchmark harness used to compare Strut (Mojo) against OpenSees (C++/Tcl).

## Goals

- Canonical model definition in JSON.
- Deterministic conversion to Tcl for OpenSees.
- Consistent, machine-readable outputs for comparison.
- Repeatable benchmarks with stored results.

Phase-0 parity contract artifacts:

- Beam-column parity contract: `docs/beam_column_parity_contract.md`
- Validation case matrix: `tests/validation/PHASE0_CASE_MATRIX.md`

## Canonical Model Format

The canonical model is JSON, versioned via `schema_version`.

Minimum required fields (v1.0):

- `schema_version`: string, e.g. `"1.0"`
- `metadata`: `{ name, units }`
- `model`: `{ ndm, ndf }`
  - DOF order for `ndf=6`: `1..6 = ux, uy, uz, rx, ry, rz` (OpenSees standard).
- `nodes`: list of `{ id, x, y, z?, constraints? }`
  - `z` is required when `ndm=3`.
  - `constraints` DOF indices must be in `1..ndf`.
- `materials`: list of `{ id, type, params }` (`Elastic`, `ElasticIsotropic`, `Steel01`, `Steel02`, `Concrete01`, `Concrete02`, `ENT`, `Parallel`)
  - `Elastic` takes `params.E` and optional `params.eta` and `params.Eneg`. The compression modulus defaults to `E`, and the viscous coefficient defaults to zero.
  - `PySimple2` takes `params.soilType` (1 for clay or 2 for sand), `params.pult`, `params.y50`, `params.Cd`, and optional `params.c` (default 0). The Tcl command takes the same arguments in that order. In nonlinear transient analysis with a zero-length element, the dashpot acts on the far-field share of the relative velocity. The combined material force is capped at the spring capacity.
  - `PySimple3` takes `params.pult`, `params.pyield`, `params.ke`, `params.C`, and optional `params.dashpot` (default 0). Tcl takes these in the same order. The spring uses the signed domain-time increment during static load and displacement control.
  - `PyLiq1` takes `params.soilType`, `params.pult`, `params.y50`, `params.Cd`, `params.c`, and `params.pRes`. `TzLiq1` takes `params.tzType`, `params.tult`, `params.z50`, and `params.c`. Both accept `params.solidElem1` and `params.solidElem2` or `params.timeSeries`. Tcl takes the material parameters in that order, followed by the two tags or `-timeSeries tag`. Use `updateMaterialStage -material tag -stage 1` to capture the consolidation stress on the next trial update.
  - The liquefied springs read the effective normal stresses at the soil integration points. For `quadUP`, `9_4_QuadUP`, or `SSPquadUP`, use a `PressureDependMultiYield` or `PressureDependMultiYield02` solid. `SSPquadUP` also accepts an `InitialStateAnalysisWrapper` around either solid and preserves its strain offset through an initial-state reset. For a staged reset that reuses the active Newmark integrator, `preserve_newmark_on_initial_state_reset: true` carries its kinematic history forward. Tcl import sets that field for a reset followed by analysis with the same Newmark integrator. For a displacement-based `quad` or `SSPquad`, use `FluidSolidPorous` with `params.nd: 2`, `params.material` for the multi-yield skeleton, `params.bulkModulus`, and optional `params.atmPressure` (default 101). Its own stage change activates excess pore pressure. The spring subtracts that pressure from the stress read through the wrapper.
  - `TzSandCPT` takes `params.qc`, `params.sigma`, `params.D`, `params.t`, `params.h`, `params.dz`, `params.dcpt`, `params.pa`, and optional `params.delta_f` (default 29 degrees), in Tcl order. Positive and negative displacements follow the compression and tension curves, respectively.
  - `QbSandCPT` takes `params.qp`, `params.D`, `params.t`, and `params.dcpt`, in Tcl order. Positive displacement mobilizes the discretized tip resistance. Negative displacement gives zero force.
  - `HystereticSmooth` takes `ka`, `kb`, `fbar`, and `beta`. `HystereticAsym` takes `ka`, `kb`, `fbar`, `beta1`, `beta2`, and `gamma`.
  - `TensionOnly` takes the child material tag in `params.material`. The pinned OpenSees 3.8.0 Tcl executable rejects this command, so its unit and Mojo material-path tests use hand-derived responses.
  - `Series` takes a list of material tags in `params.materials`. The optional `params.maxIterations` and `params.tolerance` fields default to `1` and `1e-10`.
  - `InitStrainMaterial` takes the base material tag in `params.material` and the initial strain in `params.epsInit`.
  - `InitStressMaterial` takes the base material tag in `params.material` and the target initial stress in `params.sigInit`.
  - `ElasticMultiLinear` takes equally sized `params.strains` and `params.stresses` lists with at least two points. `params.eta` defaults to zero.
  - `MultiLinear` takes `params.strains` in increasing positive order and the corresponding `params.stresses`. It uses the supplied points to form the symmetric initial backbone.
  - `ElasticPPGap` takes `params.E`, `params.Fy`, and `params.gap`. Optional `params.eta` sets the post-yield stiffness ratio and `params.damage` enables gap growth without recentering.
  - `ElasticBilin` takes `E1P`, `E2P`, and `eps2P`, plus the optional group `E1N`, `E2N`, and `eps2N`. The Tcl alias `ElasticBilinear` uses the same schema.
  - `Pinching4` takes `params.values` in OpenSees argument order, with 27 values for symmetric or 38 values for asymmetric behavior. Set `params.damage` to `cycle` or `energy`.
  - `ReinforcingSteel` takes the six base OpenSees numbers in `params.values`. When Tcl options are present the converter appends the buckling model (0, 1 for Gomes–Appleton, 2 for Dhakal–Maekawa), slenderness, buckling coefficient, reduction and residual fraction, the three fatigue numbers, the three Menegotto–Pinto numbers, and the two isotropic hardening numbers.
  - `Concrete04` takes `fpc`, `epsc0`, `epscu` and `Ec`, with optional `ft` and `etu` as a pair. The optional terminal tensile stress ratio `beta` defaults to `0.1`.
  - `Concrete06` takes `fc`, `eo`, `r`, `k`, `alphaC`, `fcr`, `ecr`, `b` and `alphaT`.
  - `Steel4` uses 25 normalized `params.values` entries. They contain yield stress and elastic modulus, four kinematic numbers for each direction, five positive and four negative isotropic numbers, two ultimate-strength numbers for each direction, memory size, and initial stress.
  - `BoucWen` takes `alpha`, `k0`, `n`, `gamma`, `beta`, `A0`, `deltaA`, `deltaNu` and `deltaEta`. Optional `tolerance` and `maxIterations` default to `1e-8` and `20`.
  - `SelfCentering` takes `k1`, `k2`, `ActF` and `beta`. The optional slip deformation `SlipDef`, bearing deformation `BearDef`, and bearing stiffness ratio `rBear` default to zero.
  - `HystereticSM` uses normalized `params.values` with seven force-deformation pairs in each direction, oriented as magnitudes. The final nine entries are the two pinch ratios, the two damage coefficients, `beta`, the two envelope degradation coefficients, and the two yield rotations as magnitudes. The Tcl converter expands shorter envelopes using the OpenSees interpolation points and supports the symmetric, asymmetric, and XY-order forms. The limit-state recorder flags and input-printing flags produce unsupported-option errors.
  - `IMKBilin` takes the 21 numeric parameters in OpenSees order in `params.values`.
  - `IMKPinching` takes the 25 numeric parameters in OpenSees order in `params.values`.
- `friction_models`: optional list of definitions with `id`, `type`, and these type-specific fields.
  - `Coulomb`: `mu`.
  - `VelDependent`: `muSlow`, `muFast`, `transRate`.
  - `VelPressureDep`: `muSlow`, `muFast0`, `A`, `deltaMu`, `alpha`, `transRate`.
  - `VelNormalFrcDep`: `aSlow`, `nSlow`, `aFast`, `nFast`, `alpha0`, `alpha1`, `alpha2`, `maxMuFact`.
  - `VelDepMultiLinear`: `velocities` and `coefficients` arrays containing 2 to 64 pairs in increasing velocity order.
- `sections`: list of `{ id, type, params }`
  - Elastic: `ElasticSection2d`, `ElasticSection3d`, `ElasticMembranePlateSection`
  - Fiber (infrastructure): `FiberSection2d`, `FiberSection3d`
    - `FiberSection3d` beam-column runtime use requires positive `params.G` and `params.J` for torsion stiffness.
    - `params.patches`: list of patches:
      - `rect`: `{ type: "rect", material, num_subdiv_y, num_subdiv_z, y_i, z_i, y_j, z_j }`
      - `quadr`: `{ type: "quadr", material, num_subdiv_y, num_subdiv_z, y_i, z_i, y_j, z_j, y_k, z_k, y_l, z_l }`
    - `params.layers`: list of `straight` layers:
      - `{ type: "straight", material, num_bars, bar_area, y_start, z_start, y_end, z_end }`
- `elements`: list of `{ id, type, nodes, section, geomTransf }`
  - The elastomeric plasticity, elastomeric Bouc-Wen, flat-slider, single-FP, and RJWatson bearings connect two 2D/3-DOF or 3D/6-DOF nodes. They take `kInit` and a `materials` array. The first four types use material order `P, Mz` (2D) or `P, T, My, Mz` (3D). Optional fields are `orient: {x?, y}`, `shearDist: [ratio]`, `doRayleigh`, and `mass`. The 2D orientation requires both axes when supplied. Coincident end nodes require both axes in either dimension.
    - `elastomericBearingPlasticity` requires `qd`, `alpha1`, `alpha2`, and `mu`.
    - `elastomericBearingBoucWen` also requires `eta`, `beta`, and `gamma`. Its local Newton iteration uses `maxIter` and `tol` (Tcl `-iter maxIter tol`), which default to 25 and `1e-12`. OpenSees rejects an update that reaches the iteration cap, even when the final correction is below tolerance.
    - `flatSliderBearing` and `singleFPBearing` require a `friction_model` ID. Their local shear-force iteration uses `maxIter` and `tol` (Tcl `-iter maxIter tol`), which default to 25 and `1e-12`. Both use a default `shearDist` ratio of zero.
    - `singleFPBearing` requires `Reff` and accepts `inclVertDisp` and `kFactUplift` (default `1e-6`). The 2D Tcl form uses the default shear distance because the OpenSees 3.8.0 factory ignores `-shearDist`.
    - `RJWatsonEqsBearing` uses materials in the order `P, Vy, Mz` (2D) or `P, Vy, Vz, T, My, Mz` (3D). It requires a `friction_model` ID and accepts `maxIter`, `tol`, and `kFactUplift`. The `Vy` and `Vz` springs act in parallel with the sliding interface.
    - `TripleFrictionPendulum` uses two 3D/6-DOF nodes with axial response along global Z. It takes three `friction_models` IDs and four `materials` IDs in the order `P, Mz, Mx, My`. The `effective_lengths` and `displacement_limits` arrays contain three values each. The remaining fields are `weight`, `uy`, `kvt`, `minFv`, and `tol` in Tcl positional order.
    - `ElastomericX` connects two 3D/6-DOF nodes. It takes `qd`, `alpha`, `Gr`, `Kbulk`, `D1`, `D2`, `ts`, `tr`, and `n`. Optional fields are `orient: {x, y}`, `kc` (10), `PhiM` (0.5), `ac` (1), `shearDist: [ratio]` (0.5), `mass` (0), `cd` (0), and `tc` (0). Tcl takes six orientation components before the other optional values.
    - The `ElastomericX` Boolean fields `cavitation`, `buckling`, `shear_stiffness_variation`, and `vertical_stiffness_variation` default to false. Their positional Tcl tags enable the feature when equal to 1. Shear damping uses the trial velocity and the elapsed domain time since the last commit.
    - `LeadRubberX` shares the `ElastomericX` inputs. Its optional thermal parameters are `lead_density` (11200), `lead_specific_heat` (130), `steel_conductivity` (50), and `steel_diffusivity` (1.41e-5). Tcl specifies those parameters before the Boolean tags and appends the `lead_heating` tag after them. Heating defaults to false.
    - `HDR` connects two 3D/6-DOF nodes. It takes `Gr`, `Kbulk`, `D1`, `D2`, `ts`, `tr`, `n`, `a1`, `a2`, `a3`, `b1`, `b2`, `b3`, `c1`, `c2`, `c3`, and `c4` in positional Tcl order. It accepts the same optional orientation, cavitation and geometry values as `ElastomericX`. Cavitation, buckling, and vertical stiffness variation are built into the element.
    - In live Tcl, a local bearing iteration failure returns a failed `analyze` step and restores the committed state so the script can reduce its increment and retry. The displacement-control predictor returns `-2` on a failed update. Failures within the equilibrium algorithm return `-3`.
    - Tcl bearing recorders accept `force`, `localForce`, `basicForce`, and `basicDisplacement`.
  - `MultiFP2d` connects two 2D nodes with two or three DOFs each and uses global X for slip and global Y for axial response. Tcl also accepts `MultiFPB2d`. Both forms require `weight` for initial stiffness and use the negative of the last committed axial force to scale the trial shear response.
    - The Tcl `-material frictionMat verticalMat W0` form takes `materials: [frictionMat, verticalMat]` and `weight`.
    - The Tcl `-triple` form takes five three-entry arrays in positional order, represented as `radii`, `heights`, `outside_diameters`, `inside_diameters`, and `friction_coefficients`. The final Tcl arguments are `vertical_stiffness` and `weight`. The resulting lateral envelope displacements must be strictly increasing.
    - Use a global `force` recorder for this element.
  - `MVLEM`: `{ id, type, nodes, density, c, shear_material, fibers }`.
    Each fiber contains `width`, `thickness`, `rho`, `concrete`, and `steel`.
    The element connects two 2D, 3-DOF nodes ordered vertically from bottom to top.
  - `tri31` uses three counterclockwise nodes, `thickness`, `material` referencing an `ElasticIsotropic` material, and `formulation: "PlaneStress" | "PlaneStrain"`. Its supported Tcl form takes no optional element pressure, density override, or body-force arguments.
  - `zeroLengthContact2D` connects two planar nodes with matching DOF counts. Supply the secondary node first and the primary node second. The JSON fields are `nodes`, `Kn`, `Kt`, `friction`, and `normal: [Nx, Ny]`. Tcl takes `tag secondary primary Kn Kt friction -normal Nx Ny`. The normal points outward from the primary node. The element assembles penalty normal force and Coulomb stick-slip shear, and supports the global force recorder.
  - `zeroLengthContact3D` connects secondary and primary nodes with three translational DOFs each. Supply `nodes`, `Kn`, `Kt`, `friction`, `cohesion`, and `direction` in Tcl order. Directions 1 through 3 use the corresponding positive global axis. Direction 0 uses cylindrical contact about optional `origin: [x, y]`, which defaults to `[0, 0]`. The global force recorder reports both nodes' force components.
  - `zeroLengthContactNTS2D` takes `nodes` with the secondary group first, `secondary_count`, `Kn`, `Kt`, and the friction angle `phi` in degrees. Tcl takes `tag -sNdNum secondaryCount -pNdNum primaryCount -Nodes nodeTags Kn Kt phi`. The order within each group defines the segments and the orientation of their normals. All participating nodes have two translational DOFs.
  - `ASDEmbeddedNodeElement` takes `nodes: [constrained, retained1, retained2, retained3]` for triangular support. Append a fourth retained node for a spatial tetrahedron. Set `K` for the displacement penalty, which defaults to `1e18`. Set `rot: true` to couple the constrained node's rotations to the retained displacement gradients when it has rotational DOFs. Set `p: true` to couple pore pressure when every node has a pressure DOF (three DOFs in 2D or four in 3D). `KP` defaults to `K`. Use only one of `rot` and `p`. The Tcl options are `-rot`, `-p`, `-K K`, and `-KP KP`.
  - `PileToe3D` takes `nodes: [toe, beamI, beamJ]`, `radius`, and the subgrade coefficient `k`. The beam nodes initialize the spatial coordinate transformation, specified in JSON by `geomTransf` and optional `vecxz` as for a spatial beam. Tcl takes `tag toe beamI beamJ radius k transfTag`. The six-DOF toe node contributes global `Uz`, `Rx`, and `Ry` stiffness. Use the Tcl element recorder response `reaction` or `reactions`, or JSON `type: element_force` with `response: reaction`.
  - `zeroLengthInterface2D` uses the ordered node groups and penalties of `zeroLengthContactNTS2D`, with `secondary_dof` and `primary_dof` specifying two or three DOFs per group. The Tcl command adds `-dof secondaryDof primaryDof` before `-Nodes`. Both segment contact commands accept `-pNdNum` or `-mNdNum`. Use `type: element_local_force` with `response: pressure`, `gap`, or `stiffness` to record nodal pressure, the last tested gap at each node, or the row-major element tangent.
  - `zeroLengthContactASDimplex` takes two `nodes`, normal and tangential penalties `Kn` and `Kt`, and the friction coefficient `mu`. Optional `orient: [x, y, z]` sets the contact normal and defaults to `[1, 0, 0]`. Tcl takes `-orient x y z` in both dimensions. Set `intType: 1` (`-intType 1`) for IMPL-EX. The default is implicit. Planar nodes can have two or three DOFs. Spatial nodes can have three, four, or six DOFs. The element force recorder reports only translational components. Use `type: element_local_force` with `response` for `localForce`, `localForceImplex`, `displacement`, `localDisplacement`, `slip`, `normalContactForce`, `tangentialContactForce`, or `cres`.
  - The direct Tcl reader supports `quadUP`, `9_4_QuadUP`, `SSPquadUP`, and `SSPbrickUP` in transient analyses. Corner node velocity on DOF 3 in 2D or DOF 4 in 3D gives pore pressure. The five midside and center nodes of `9_4_QuadUP` have translational DOFs only.
  - `SSPquadUP` connects four counterclockwise 2D nodes with three DOFs each. Its required fields after `nodes` are `material`, `thickness`, `fluid_bulk`, `fluid_density`, `perm_x`, `perm_y`, `void_ratio`, and `stabilization`, in Tcl order. Tcl optionally takes `body_x` and `body_y`, followed by all four of `pressure_upper`, `pressure_lower`, `pressure_left`, and `pressure_right`. These optional fields default to zero. Use `stress` or `strain` on the element's single material point, or `stress2D3` and `strain2D3` for the three plane-strain components. Use `hPerm` or `vPerm` for permeability updates. The Tcl parameters `b1`, `b2`, `pressureUpperSide`, `pressureLowerSide`, `pressureLeftSide`, and `pressureRightSide` map to stage `ssp_quad_up_updates` entries with `element`, `parameter`, and `value` fields. A `selfWeight` element load takes `factor_x` and `factor_y`, plus an optional `factor_z`. The active pattern scales these factors before they multiply the element's body accelerations.
  - In a plane-strain `quad` domain, `InitialStateAnalysisWrapper` can wrap a 2D multi-yield soil material. `InitialStateAnalysis on` followed by `off` resets nodal response and time and applies the captured strain at each material point in the next stage.
  - A Tcl `recorder` returns its tag. `remove recorder $tag` ends that recorder at the current stage boundary, including all nodes or elements covered by the Tcl command.
  - `remove element` and `remove node` rebuild the active equations between static `LoadControl` stages of a `quad` domain without MPCs. Remove attached elements and their recorders before removing a node.
- `mp_constraints`: optional list of multi-point constraints; requires `analysis.constraints: "Transformation"` or `"Lagrange"`
  - `equalDOF`: `{ type: "equalDOF", retained_node, constrained_node, dofs }`
  - `rigidDiaphragm`: `{ type: "rigidDiaphragm", retained_node, constrained_node, perp_dirn, constrained_dofs, retained_dofs, matrix, dx, dy, dz }`
    - This is the canonical JSON/runtime shape. It matches the direct-Tcl converter output exactly.
    - Native runtime storage keeps this external JSON schema unchanged and normalizes `matrix` into fixed-size internal coefficient rows.
    - Supported OpenSees forms:
      - `ndm=3`, `ndf=6`
      - `ndm=2`, `ndf=3`
    - Canonical DOF mappings already emitted by the converter:
      - 3D `perp_dirn=3` -> `constrained_dofs = retained_dofs = [1, 2, 6]`
      - 3D `perp_dirn=2` -> `constrained_dofs = retained_dofs = [1, 3, 5]`
      - 3D `perp_dirn=1` -> `constrained_dofs = retained_dofs = [2, 3, 4]`
      - 2D `perp_dirn=3` -> `constrained_dofs = retained_dofs = [1, 2, 3]`
      - 2D `perp_dirn=1` -> `constrained_dofs = retained_dofs = [1]`
      - 2D `perp_dirn=2` -> `constrained_dofs = retained_dofs = [2]`
    - `dx`, `dy`, and `dz` are retained as canonical converter/runtime fields for diagnostics and parity work.
- `time_series`: list of `{ type, tag, ... }` (optional; top-level)
  - `Constant`: `{ tag, factor? }`
  - `Linear`: `{ tag, factor? }`
  - `Path`: `{ tag, values | values_path | path, dt? | time?, factor?, use_last? }`
    - `values_path`/`path` may be absolute or relative to the case JSON location.
  - `PathFile` (alias): same fields as `Path`, emitted/evaluated as `Path`.
  - `Trig`: `{ tag, t_start, t_finish, period, phase_shift?, factor?, zero_shift? }`
- `pattern`: (optional; top-level)
  - `Plain`: `{ type: "Plain", tag, time_series }`
  - `UniformExcitation`: `{ type: "UniformExcitation", tag, direction, accel }`
- `loads`: list of `{ node, dof, value }` (`dof` must be in `1..ndf`)
- `element_loads`: optional list of element loads.
  2D: `beamUniform { element, type, wy | w, wx? }`, `beamPoint { element, type, py, x, px? }`
  3D: `beamUniform { element, type, wy, wz, wx? }`, `beamPoint { element, type, py, pz, x, px? }`
  - `wy` (or legacy alias `w`): local y-direction uniform load intensity.
  - `wx` (optional): local x-direction uniform load intensity.
- `rayleigh`: `{ alphaM?, betaK?, betaKInit?, betaKComm? }` (optional; top-level)
  - Regional overrides use `node_alpha_m` for nodal lumped mass and
    `element_beta_k_init` for the initial stiffness of 2D elastic beams. Each
    list contains `{ tag, coefficient }` entries. Staged analysis accepts
    these overrides in a stage's `rayleigh` object.
- `analysis`: `{ type: "static_linear" | "static_nonlinear" | "transient_linear" | "transient_nonlinear" | "modal_eigen" | "staged", steps: 1, constraints?, num_modes?, dt?, max_iters?, tol?, rel_tol?, integrator?, algorithm?, stages? }`
  - `constraints`: `Plain` (default) or `Transformation`.
  - Nonlinear uniaxial materials require `static_nonlinear` or `transient_nonlinear`.
  - `modal_eigen` requires `num_modes >= 1` and positive nodal masses on free DOFs.
  - `static_nonlinear` integrator options:
    - Load control: `{ type: "LoadControl", step?, num_iter?, min_step?, max_step? }` (default). Adaptive bounds are signed.
    - Displacement control: `{ type: "DisplacementControl", node, dof, du? | targets?, num_iter?, min_du?, max_du?, initial_tangent?, signed_bounds?, cutback?, max_cutbacks? }`. `initial_tangent` uses the initial stiffness for the predictor. With `signed_bounds`, the adaptive displacement increment is clamped to the signed interval `[min_du, max_du]`. The Tcl converter sets this when it reads the positional adaptive arguments.
    - Minimum unbalanced displacement norm: `{ type: "MinUnbalDispNorm", step, num_iter?, min_step?, max_step?, use_determinant? }`. The bounds default to `step` and `num_iter` defaults to 1. Tcl requires all three adaptive arguments before `-det` or `-determinant`.
    - Equilibrium path: `{ type: "EQPath", arc_length, method }`. Tcl takes `EQPath arcLength method` with methods 1 through 9.
    - Arc-length control: `{ type: "ArcLength" | "ArcLength1", arc_length, alpha? }`. Use proportional Plain nodal loads with a Linear time series.
    - `algorithm`: `"Newton"` (default), `"ModifiedNewton"`, `"ModifiedNewtonInitial"`, `"Broyden"`, `"BFGS"`, `"KrylovNewton"`, `"NewtonLineSearch"`, `"SecantNewton"`, `"RaphsonNewton"`, `"PeriodicNewton"`, `"ExpressNewton"`, or `"NewtonHallM"`
    - `test_type` selects a nonlinear convergence test from the list below.
    - optional fallback controls:
      - `fallback_algorithm: "Newton" | "ModifiedNewton" | "ModifiedNewtonInitial"`
      - `fallback_test_type`, `fallback_tol`, `fallback_rel_tol`, `fallback_max_iters`
  - Both transient analysis types require `dt > 0`. `transient_linear` applies one correction per step.
  - Transient integrator options
    - `{ type: "Newmark", gamma?, beta?, form?: "D" | "V" | "A" }`. The default is displacement form.
    - `{ type: "HHT", alpha_f, gamma?, beta? }` and `{ type: "GeneralizedAlpha", alpha_m, alpha_f, gamma?, beta? }`. Canonical JSON names the coefficients. The OpenSees 3.8.0 Tcl parser passes GeneralizedAlpha's optional coefficients in beta, gamma order.
    - `{ type: "TRBDF2" | "Bathe" | "Houbolt" }` and `{ type: "BackwardEuler", option?: 0 | 1 }`. Bathe is a Tcl alias for TRBDF2. BackwardEuler option 1 uses two-point acceleration.
    - `{ type: "WilsonTheta", theta }` and `{ type: "Collocation", theta, beta?, gamma? }`.
    - `{ type: "CentralDifference" | "ExplicitDifference" }` and `{ type: "NewmarkExplicit", gamma }`. `Explicitdifference` is also accepted.
    - `{ type: "HHTExplicit", alpha_f, gamma?, update_element_disp? }` uses `gamma = 0.5` by default.
    - `{ type: "KRAlphaExplicit", rho_inf, update_element_disp? }`.
    - `{ type: "AlphaOS", alpha_f, beta?, gamma?, update_element_disp? }` derives omitted coefficients from `alpha_f`.
    - `{ type: "AlphaOSGeneralized", rho_inf, update_element_disp? }` or `{ type: "AlphaOSGeneralized", alpha_m, alpha_f, beta, gamma, update_element_disp? }`.
    - The single-update methods use `algorithm: "Linear"`. They also accept `system: "Diagonal"`, which discards off-diagonal entries. The optional boolean `update_element_disp` defaults to `false`. Setting it to `true` makes the elements update with the full displacement at commit, matching Tcl's `-updateElemDisp`.
  - `transient_nonlinear` requires `dt > 0` and supports:
    - `algorithm`: accepts the same algorithms as `static_nonlinear`
    - `test_type` selects a nonlinear convergence test from the list below.
    - optional fallback controls:
      - `fallback_algorithm: "Newton" | "ModifiedNewton" | "ModifiedNewtonInitial" | "Broyden" | "NewtonLineSearch"`
      - `fallback_test_type`, `fallback_tol`, `fallback_rel_tol`, `fallback_max_iters`
  - Both nonlinear analyses accept `NormUnbalance` (default), `NormDispIncr`, `EnergyIncr`, `RelativeNormDispIncr`, `RelativeNormUnbalance`, `RelativeEnergyIncr`, `RelativeTotalNormDispIncr`, `FixedNumIter`, `NormDispAndUnbalance`, and `NormDispOrUnbalance`.
    - Set `test_extra_args` to `[normType]` to choose the norm order (default 2). A nonpositive order selects the infinity norm. The three absolute tests also accept `[normType, maxTol]`.
    - Set `test_unbalance_tol` for the second tolerance in a combined test. Its optional `test_max_incr` defaults to `max_iters`.
    - `FixedNumIter` uses `max_iters` as its target. Print flags 5 and 6 allow other tests to accept a step when the iteration or increase limit is reached.
    - JSON also accepts `MaxDispIncr`, equivalent to `NormDispIncr` with the infinity norm. The corresponding OpenSees Tcl syntax is `test NormDispIncr tol maxIters printFlag 0`.
  - `NewtonLineSearch` accepts `algorithm_options.type` (`InitialInterpolated`, `Bisection`, `Secant`, or `RegulaFalsi`), `tol` (default 0.8), `maxIter` (10), `minEta` (0.1), `maxEta` (10), and `pFlag` (1). `LinearInterpolated` is a Tcl alias for `RegulaFalsi`.
  - Both nonlinear analyses accept BFGS in `analysis.algorithm` or a `solver_chain` attempt. Set `algorithm_options.max_iters` to the maximum number of secant corrections per tangent cycle (default 10). The convergence test's `max_iters` limits tangent cycles.
  - BFGS accepts `algorithm_options.tangent` values `"current"` (default) and `"initial"`. With Newmark, `"secant"` uses the nodal mass and damping contributions to the tangent plus constraint terms. With DisplacementControl, `"secant"` uses the element tangent scratch matrices populated by the predictor. OpenSees shares these matrices among elements of the same local DOF count up to 64.
    - On a single elastic zero-length spring under LoadControl, OpenSees 3.8.0 reports a zero pivot and returns success with BandGeneral, while ProfileSPD returns `-3`. Strut supports static `BFGS -secant` with DisplacementControl.
  - `SecantNewton`, `RaphsonNewton`, and `PeriodicNewton` accept `algorithm_options.increment` for the first tangent of each step and `iterate` for later tangent updates. Both default to `"current"` and also accept `"initial"` and `"noTangent"`. A static `"noTangent"` increment requires DisplacementControl's predictor.
    - `SecantNewton` and `PeriodicNewton` accept `maxDim` (default 3) to control the interval between tangent updates. `SecantNewton` also accepts `numTerms` (default 2) and `cutOut: [R1, R2]`. The bare Tcl `SecantNewton -initial` flag leaves the tangent settings at their existing values in OpenSees 3.8.0.
    - With a current correction tangent, `PeriodicNewton` refreshes after the first correction and then after each interval.
  - `ExpressNewton` takes `algorithm_options.nIter` (default 2), `kMultiplier` (default 1), `tangent` (`"current"` or `"initial"`), and `factorOnce` (default false). It performs a fixed number of corrections, independent of the convergence test. The stiffness multiplier applies to element stiffness, with mass, damping, and constraint terms added at their usual scale.
  - `NewtonHallM` requires `algorithm_options.initialFactor`. Set `method` to `"exp"` (default), `"sigmoid"`, or `"constant"`. The exponential and sigmoid methods use `alpha` (default 0.01). In sigmoid mode `c` is the midpoint. In constant mode `c` is the current tangent multiplier. Its default is 100. OpenSees accepts `NewtonHall` as an alias.
  - OpenSees 3.8.0 has no Tcl `AcceleratedNewton` algorithm.
  - `staged` analysis:
    - `analysis.stages`: non-empty list of stage objects
    - stage fields: `analysis` (required), optional `pattern`, `time_series`, `loads`, `element_loads`, `rayleigh`, `load_const`
    - `constant_loads` and `constant_element_loads` apply at unit scale alongside the stage pattern.
    - `sample_before` identifies zero-based node displacement recorders to sample from the committed state before the stage.
    - `resume_load_control` carries the last load increment and iteration count into the next stage when Tcl reuses the same integrator.
    - Displacement control can use `displacement_limit` to stop between steps once the controlled node reaches the limit.
    - stage `analysis.type` supports `static_linear`, `static_nonlinear`, `transient_linear`, `transient_nonlinear`, `modal_eigen`
- `masses`: list of `{ node, dof, value }` (optional; nodal lumped masses for dynamics)
- `recorders`: list of
  - `{ type: "node_displacement", nodes, dofs, output }` (`dofs` in `1..ndf`)
  - `{ type: "element_force", elements, output }` (`truss`, `elasticBeamColumn2d`, `elasticBeamColumn3d`, `forceBeamColumn2d`, `forceBeamColumn3d`, `dispBeamColumn2d`, `dispBeamColumn3d`)
  - `{ type: "node_reaction", nodes, dofs, output }` (`dofs` in `1..ndf`)
  - `{ type: "drift", i_node, j_node, dof, perp_dirn, output }`
  - `{ type: "envelope_element_force", elements, output }` (`truss`, `elasticBeamColumn2d`, `elasticBeamColumn3d`, `forceBeamColumn2d`, `forceBeamColumn3d`, `dispBeamColumn2d`, `dispBeamColumn3d`)
  - `{ type: "section_force", elements, section | sections, output }` (`forceBeamColumn2d`, `forceBeamColumn3d`, `dispBeamColumn2d`, `dispBeamColumn3d`)
  - `{ type: "section_deformation", elements, section | sections, output }` (`forceBeamColumn2d`, `forceBeamColumn3d`, `dispBeamColumn2d`, `dispBeamColumn3d`)
  - `{ type: "modal_eigen", modes, nodes, dofs, output }`
  - In staged cases, `start_stage` optionally sets the zero-based index at
    which a recorder starts collecting output.
- `parity_mode`: `"step"` (default) or `"max_abs"` (optional; top-level)
  - `step`: compare each transient step and the final static step. Set `parity_history` to `true` to compare each static step.
  - `max_abs`: compare component-wise peak absolute response across the full history.
- `benchmark_size`: `"small" | "medium" | "large"` (optional; top-level benchmark/plot override)
- `benchmark_skip`: reason string (optional; direct Tcl manifests). The benchmark runner leaves the case out and logs the reason. The parity suite still runs it.

Current limitation: `forceBeamColumn2d`/`dispBeamColumn2d` support is currently limited to:
- `geomTransf: Linear | PDelta`
- `integration: Lobatto | Legendre | Radau`
- `num_int_pts`: scheme-valid (`Lobatto >= 2`, `Legendre >= 1`, `Radau >= 1`)
- `analysis.type: static_linear | static_nonlinear | transient_nonlinear | staged`

The 2D Tcl `beamWithHinges` converter uses the six-point HingeRadau rule.
The first and last points take the end sections, and the interior points take
the elastic member section. The end sections support independent `P` and
`Mz` responses through `section Aggregator`.

Current limitation: `forceBeamColumn3d`/`dispBeamColumn3d` support is currently limited to:
- `section: ElasticSection3d | FiberSection3d`
- `geomTransf: Linear | PDelta | Corotational`
- `integration: Lobatto | Legendre | Radau`
- `num_int_pts`: scheme-valid (`Lobatto >= 2`, `Legendre >= 1`, `Radau >= 1`)
- `FiberSection3d` runtime use requires positive `G` and `J` in section params.
- 3D section recorders are available for `section_force` (`N`, `Mz`, `My`, `T`) and `section_deformation` (`eps0`, `kappa_z`, `kappa_y`, `twist`), matching OpenSees recorder ordering. For a 3D section with an additional elastic torsion response from `section Aggregator`, the final recorder column contains that response. Force-based elements add the two torsional flexibilities and displacement-based elements add the two stiffnesses.

## Harness Workflow

1. JSON-authored cases use `scripts/json_to_tcl.py` to convert JSON models to deterministic Tcl when OpenSees reference generation is needed.
2. Direct-Tcl cases stage the Tcl bundle for OpenSees and parse the same staged Tcl into Strut input. A `direct_tcl_case.json` can set `"tcl_source_version": "3.7.1"` next to `entry_tcl`. Staging converts legacy inline `Series` and `Path` assignments into tagged `timeSeries Path` commands for OpenSees 3.8.0.
3. `scripts/run_case.py` runs native Linux OpenSees to produce reference outputs, then runs Strut on either JSON input or direct Tcl input.
4. `scripts/run_strut_case.py` runs the current Strut implementation and writes outputs.
5. `scripts/compare_case.py` compares recorder outputs with recorder-specific tolerances and can load direct-Tcl parity metadata straight from the Tcl parser.
6. `uv run run_tests.py` builds the solver, then runs unit, schema, and parity checks.
7. `scripts/run_and_plot_case.py <case.json>` runs a JSON-authored case and generates overlay plots for all comparable `.out` files/components.

### Direct-Tcl case manifests

- `entry_tcl` is the repository-relative path to the entry script.
The PlanarTruss verification manifests run the two published domains independently.
Each selects its model through `tcl_prelude` and compares its nodal displacement
and element forces through file recorders.

- `source_url` identifies the published model. Use a versioned URL when the upstream source has a pinned tag or commit.
- `reference` records the publication or model citation when available.
- `enabled` controls inclusion in the default suite. Use `disabled_reason` to record the features or parity checks that block a disabled case.
- `tcl_source_version` identifies the Tcl dialect used by a published script
  when it needs an upgrade. `tcl_upgrade_note` records the rewrites that apply
  to that case.
- `replay_tcl` opts a script into multi-domain parity. Use `"domains"` for a
  sequence of independent models and `"live"` when Tcl branches on the
  result of `analyze` or a solver query.
- `recorder_sample_dt` applies a positive `-dT` interval to line-based
  `recorder Node` and `recorder Element` commands in the mirrored scripts.
  Both engines use the sampled histories while the original analysis steps
  and time increments are preserved.
- `transient_step_cap` sets a `step_variable` and positive `max_steps`.
  Both engines cap that variable immediately before the entry script first
  calls `analyze` with it. The script computes its time increment and runs
  earlier analysis phases as published. Any subsequent retry code sees the
  same capped step count.

Compatibility changes run on the harness copy. Recorder instrumentation can capture results the upstream script reports through the console.

### Tcl dialect upgrades

`scripts/direct_tcl_dialects.py` registers each upgrade by its source dialect
and the next version on the path to the pinned binary. The harness applies
those passes in order to each Tcl file in the mirrored case directory, after
staging case assets and before either engine runs. Staged Tcl files, including
sourced helpers, are part of the parity cache hash. Omit `tcl_source_version`
to skip the upgrade pass. A version equal to the binary pin also skips the
pass. To move the binary pin from 3.7.1 to 3.8.0, register the legacy `Series`
upgrade under `3.7.1` so both existing dialects pick it up automatically.

- `3.0.2` adds `-GJ 1.0e-10` to `section Fiber` and `section fiberSec` with
  an omitted torsion argument when the active Tcl model is 3D. The runtime
  dimension check also covers procedures shared by 2D and 3D models. The
  V3.0.2 parser reads `-GJ` into its local `GJ` variable when explicitly
  supplied. With no option it bypasses that variable and calls
  `FiberSection3d` with null torsion, whose elastic fallback is `1.0e-10`.
  [V3.0.2 section parser](https://github.com/OpenSees/OpenSees/blob/V3.0.2/SRC/material/section/TclModelBuilderSectionCommand.cpp#L1942-L1965) ·
  [V3.0.2 fiber constructor](https://github.com/OpenSees/OpenSees/blob/V3.0.2/SRC/material/section/FiberSection3d.cpp#L125-L131)
- `openseesrt-fd3958f` covers the STAIRlab Gallery snapshot `fd3958f` using
  xara parser revision `856acc159ca789d4796cf3234ee499a422781c14`, pinned in
  `reference-data.lock.json`. It converts positional `model basic` dimensions
  to `-ndm` and `-ndf` and maps the `FiberSec` alias to `Fiber`.
  [Gallery snapshot](https://github.com/peer-open-source/opensees-gallery/tree/fd3958fde8a3d0a350321b3fbdd3f415ee16e2a2) ·
  [xara model parser](https://github.com/peer-open-source/xara/blob/856acc159ca789d4796cf3234ee499a422781c14/SRC/runtime/commands/modeling/model.cpp#L66-L156) ·
  [xara section aliases](https://github.com/peer-open-source/xara/blob/856acc159ca789d4796cf3234ee499a422781c14/SRC/runtime/commands/modeling/section.cpp#L259-L279)
- The same gallery pass converts a complete keyword `nDMaterial DruckerPrager`
  parameter list to positional Tcl in constructor order. Omitted mass density
  and atmospheric pressure use xara's defaults of `0.0` and `101.0`.
  [xara defaults](https://github.com/peer-open-source/xara/blob/856acc159ca789d4796cf3234ee499a422781c14/SRC/runtime/commands/modeling/material/plastic.cpp#L77-L111) ·
  [xara DruckerPrager constructor call](https://github.com/peer-open-source/xara/blob/856acc159ca789d4796cf3234ee499a422781c14/SRC/runtime/commands/modeling/material/plastic.cpp#L906-L920) ·
  [3.7.1 material parser](https://github.com/OpenSees/OpenSees/blob/v3.7.1/SRC/material/nD/UWmaterials/DruckerPrager.cpp#L57-L105)
- The gallery `SSPquad` positional form moves the material tag before the
  formulation and the thickness after it. The xara quad parser reads
  pressure and density before the body forces. Its SSPquad uses the
  material's mass density and forwards only the body forces, as does the
  OpenSees form. Both versions of `LayeredShell` require a section tag,
  layer count and material-first layer pairs. The published ConcretePanel
  declaration is malformed in both.
  [xara quad parser](https://github.com/peer-open-source/xara/blob/856acc159ca789d4796cf3234ee499a422781c14/SRC/runtime/commands/modeling/element/plane.cpp#L176-L208) ·
  [xara SSPquad implementation](https://github.com/peer-open-source/xara/blob/856acc159ca789d4796cf3234ee499a422781c14/SRC/element/community/UWelements/SSPquad.cpp#L259-L282) ·
  [3.7.1 SSPquad parser](https://github.com/OpenSees/OpenSees/blob/v3.7.1/SRC/element/UWelements/SSPquad.cpp#L54-L118) ·
  [xara LayeredShell parser](https://github.com/peer-open-source/xara/blob/856acc159ca789d4796cf3234ee499a422781c14/SRC/runtime/commands/modeling/section/shell.cpp#L143-L218) ·
  [3.7.1 LayeredShell parser](https://github.com/OpenSees/OpenSees/blob/v3.7.1/SRC/material/section/LayeredShellFiberSection.cpp#L41-L137)

### OpenSees 3.8.0 behaviour

- Tcl `groundMotion` derives missing velocity and acceleration with the
  trapezoidal recurrence and integrates missing displacement. Strut samples
  from the source series' start time and holds the generated Path's last
  value. Tcl defaults to `-dtInt 0.01`. The separate OPS entry point uses
  the source series' time increment. [GroundMotion](https://github.com/OpenSees/OpenSees/blob/v3.8.0/SRC/domain/groundMotion/GroundMotion.cpp) · [Tcl parser](https://github.com/OpenSees/OpenSees/blob/v3.8.0/SRC/domain/groundMotion/TclGroundMotionCommand.cpp) · [Trapezoidal integrator](https://github.com/OpenSees/OpenSees/blob/v3.8.0/SRC/domain/pattern/TrapezoidalTimeSeriesIntegrator.cpp)
- The 3D frame examples retain the existing fixed support displacements and
  apply the imposed velocities and accelerations during Newmark analysis.
  For the constant-velocity `quadUP` boundary, Strut applies the generated
  acceleration through the coupled pressure mass matrix.
  [ImposedMotionSP](https://github.com/OpenSees/OpenSees/blob/v3.8.0/SRC/domain/constraints/ImposedMotionSP.cpp)
- The excavation case uses `updateMaterialStage` with
  `PressureDependMultiYield02`. OpenSees routes a bare `materialState`
  on `FourNodeQuad` to the material-point handler, which requires a point
  number and parameter name. The pinned binary uses
  OpenBLAS `DGELS` for the KrylovNewton least-squares step, and swapping
  that routine alone reproduces the difference from the 3.7.1 reference
  build. The case is disabled because late-lift shear stresses exceed the
  existing parity tolerance. For `PressureIndependMultiYield`, the OPS
  parser requires friction angle, reference pressure, and pressure exponent.
  The legacy Tcl parser defaults them to 0, 100, and 0. [Quad parameter routing](https://github.com/OpenSees/OpenSees/blob/v3.8.0/SRC/element/fourNodeQuad/FourNodeQuad.cpp) · [KrylovNewton](https://github.com/OpenSees/OpenSees/blob/v3.8.0/SRC/analysis/algorithm/equiSolnAlgo/KrylovNewton.cpp) · [Tcl material parser](https://github.com/OpenSees/OpenSees/blob/v3.8.0/SRC/material/nD/TclModelBuilderNDMaterialCommand.cpp)

### Multi-domain and live Tcl

Replay keeps a single Tcl interpreter, so script variables and procedures
survive `wipe`. Each domain has its own Strut model and analysis history.
OpenSees runs the mirrored script once. The harness snapshots each domain's
recorder outputs after `wipe` closes them and at script completion. Parity
compares every captured history under `__strut_domains/<number>/`, including
successive domains that write the same filename. As with ordinary direct Tcl
recorders, parity compares response columns after dropping the optional time
column. Explicit `getTime` queries are compared separately.

Live replay compares the return status of each `analyze` call and records the
steps that committed. Static `initialize` and explicit `record` also sample the
supported displacement and element-force recorders at the committed state.
Tcl `recorder Node ... "eigen 1"` samples the cached mode shape at `record` or
an analysis commit. `eigen 0` samples all modes. For each row, parity compares
the unit-normalized shape and aligns its sign across the whole selected set of
nodes and DOFs. Eigenvalues are checked in the Tcl query output.

The live Ex9 section cases record the control-node curvature and the restrained
node's moment reaction through the published cutback loops. The latter checks
the physical quantity written to the original `Mphi.out` pseudo-time column.
The standalone Ex7 and Ex8 frame builds use the source's suggested
Transformation handler on both engines. This enforces fixed supports and
diaphragm constraints without the reference wrapper's finite penalty
displacement.

In live mode, Strut starts a Mojo solver process when an analysis or eigenvalue
query first needs it.
Each `analyze` advances the committed domain.
Tcl can inspect nodal displacement, velocity, acceleration and reactions,
element responses, time, and eigenvalues between calls. An unsuccessful
equilibrium iteration returns `-3`. Node and material state and the domain clock
return to the last committed step. Any successful steps in the same call remain
committed. `wipe` closes the domain and flushes its recorders. The next analysis
sends the new model over the existing process's input pipe.

Consecutive `analyze` calls with the same settings keep the static nonlinear
or Newmark driver active. The driver serves committed-state queries between
calls and retains its workspaces, matrix structure, and factors for reuse as
the analysis algorithm allows. A changed step size, algorithm, test, load, or
recorder set starts a new driver on the committed domain. Tcl controls
convergence fallbacks one call at a time, including when it switches back to
the starting algorithm and test.

HSConstraint, ArcLength, and ArcLength1 retain their reference load and last
load increment when Tcl changes the solution algorithm. MinUnbalDispNorm also
retains its predictor size, update count, and determinant sign. In a
Tcl-converted batch, a stage carries `resume_static_path: true` when it uses
the same integrator object as the previous stage, and `false` when Tcl
replaced it. Both start at the preceding stage's committed time unless
`start_time` is provided. `refresh_static_reference: true` recomputes the
reference load after a pattern change. Adaptive DisplacementControl retains its step size
and iteration count until Tcl replaces the integrator.

Unsupported operations, including prescribed support motions, switch the
current domain to history replay.
Set `STRUT_TCL_SESSION=0` to force live replay, or
`STRUT_TCL_SESSION=required` to surface an unsupported session operation as an
error. The harness compares Tcl query results in command order within each
response type. The ordinary direct-Tcl path records the script into one staged
input and sends it to the batch solver over stdin.

Build another domain with `wipe` before changing nodes, elements or material
definitions after an analysis. Stage commands can change loads, time series and
analysis controls in the current domain.

One-dimensional Tcl models support `truss`, `corotTruss` and `zeroLength`.
The Python solver entry point uses the planar assembly with a fixed
transverse DOF on each node. Initial 1D and 2D Tcl eigen queries assemble
nodal and element mass, including `-cMass` on elastic and displacement-based
2D beams. The solver uses the committed tangent for supported queries after
`analyze`. Those queries currently require lumped mass. The time series
verification runs the four local Path cases from TimeSeriesTest.tcl.

Standard Tcl eigen queries use the reduced tangent stiffness with unit mass.
The 2D beam and section gallery sweep asks OpenSees for its symmetric-band
backend, which supports the standard problem in 3.7.1. Both beam and section
sweeps use live replay to compare the published domains and query results.

The excavation example combines plane-strain soil, displacement-based beam
columns, and frictional beam contact. The solver uses three DOFs at each
beam end and two at both the secondary and multiplier nodes. Initial-state
reset retains the wrapped soil strains, resets the beam and contact trial
state, and restarts the analysis clock. Subsequent LoadControl stages can
remove the excavated soil and contact elements and their nodes. The mirrored
Tcl removes the temporary tag-zero parameter after each
`InitialStateAnalysis` command so OpenSees can release the domain, and
records the published outputs at full precision.

Coupled transient Tcl models can change permeability between analysis stages.
With `Transformation`, a `MultipleSupport` pattern can prescribe pore pressure
using `groundMotion Plain -vel` with an inline `Constant` series and
`imposedMotion` on an independent pressure DOF. Multiple
`UniformExcitation` patterns can also run together with constant nodal loads.
The three `gallery_validation_plane_quadbending*` manifests run the four-, eight-,
and nine-node variants in separate domains. The PlanarShearWall and model-0010
manifests each select a one-story, one-bay brick domain from their upstream
sweeps, using SSPbrick and stdBrick respectively.

Continuum integration-point recorders use OpenSees' one-based `material` index.
They expose stress and strain for the implemented continuum elements and the
five Drucker–Prager state values for stdBrick. The pinned OpenSees executable
does not register the legacy Brick8N, Brick27N, or ElasticCrossAnisotropic
commands.

For a published script with multiple analysis phases, the manifest can point to
a generated capped Tcl entry. Both engines receive the same entry. The
centrifuge cap runs the original three elastic and five elasto-plastic gravity
steps, then keeps the first adaptive shaking loop through 0.15 s. The entry
allows at most eight attempts in that loop and checks that both gravity stages
and the shaking cap are reached. The full benchmark has its own Tcl entry
with all nine adaptive loops.

## Reproduction Commands

- Run Ex2c staged parity case end-to-end:
  - `STRUT_FORCE_CASE=1 uv run scripts/run_case.py tests/validation/opensees_example_ex2c_canti2d_inelastic_fiber/direct_tcl_case.json`
- Re-run parity check only:
  - `uv run scripts/compare_case.py --case opensees_example_ex2c_canti2d_inelastic_fiber`
- Run per-case benchmark (Strut is always per-case, no archive):
  - `uv run scripts/run_benchmarks.py --cases opensees_example_ex2c_canti2d_inelastic_fiber --include-disabled --engine strut --repeat 1 --warmup 0 --no-archive`

## Output Format

Node displacement outputs are written as space-separated values with one row per analysis step (transient uses one line per time step):

```
0.0000000000000000e+00 -1.6666666666666667e-05 -2.5000000000000000e-05
```

For OpenSees, the Tcl recorder writes a space-separated vector per line. The comparator reads the last line for static cases and all lines for transient cases.

Element force outputs are written as space-separated values with one row per analysis step.
For `elasticBeamColumn2d`, `forceBeamColumn2d`, and `dispBeamColumn2d`, the vector contains 6 global end forces (3 at node 1, 3 at node 2) in the OpenSees "force" recorder ordering.
For `elasticBeamColumn3d`, `forceBeamColumn3d`, and `dispBeamColumn3d`, the vector contains 12 global end forces (6 at node 1, 6 at node 2).

Node reaction outputs are written as space-separated values with one row per analysis step. Each row contains requested reaction DOFs at the requested node.

Drift outputs are written as one scalar per row (one row per analysis step).

Envelope element force outputs are written with 3 rows:
- row 1: component-wise minima
- row 2: component-wise maxima
- row 3: component-wise absolute maxima

Modal eigen outputs are written as:
- `<output>_eigenvalues.out`: one eigenvalue per line (ascending mode order).
- `<output>_mode<k>_node<id>.out`: one line with requested DOF components of mode `k` at node `id`.

## Tolerances (Phase 0 contract)

Default recorder tolerances in `scripts/compare_case.py`:

- Nodal displacement, nodal reaction, drift, and section deformation use `atol=1e-9` and `rtol=1e-6`.
- Element and section forces, envelope recorders, modal outputs, and other recorders use `atol=1e-8` and `rtol=1e-5`.

The component-wise test is `abs(strut - reference) <= atol + rtol * abs(reference)`.
For a typed recorder history, the comparator also accepts a near-zero pair
when both magnitudes and their difference fit within `1e-8 * peak_ref` for the
same column over the whole reference history. When the model and recorder
identify quantities of the same kind in one output, those columns share a
peak. For example, translations can share with translations, and beam end
moments with other beam end moments. Rotation, translation, force, and moment
scales stay separate. The same rule applies to a final-step check.
The floor is 100 times smaller than a one-part-per-million error measured
against that response's peak. A zero history retains the regular absolute
tolerance. Modal outputs and Tcl queries use their unscaled tests.

The shared Tcl recorder wrapper sets a minimum of 17 significant digits after
Tcl expands recorder arguments on either engine. Strut's solver files use
round-trip double formatting. For converted Tcl cases, Strut is compared
directly against the original OpenSees run after the harness separately checks
the generated Tcl.

The fixture manifest can override `atol` or `rtol` for the case with
`parity_tolerance`, for a category with `parity_tolerance_by_category`, or for
a recorder type with `parity_tolerance_by_recorder`, in that order of
precedence. Put a `parity_tolerance_reason` string next to any override that
relaxes a default. Include the measured error, the affected response, and
the cause. The Tcl converter uses the defaults and the manifest controls any
exceptions.

Set `"comparison": "envelope"` in a direct-Tcl manifest when the reference
response is sensitive to equation numbering. For each recorded component, the
comparator checks the minimum, maximum, and peak absolute value across the
entire history using the default recorder tolerances. Both engines must
provide the same number of samples. Modal and native envelope recorders
retain their usual comparisons.

Every selected case must compare at least one nonempty output. Each included
recorder must exist on both sides and have matching row and column counts and
finite values, including when comparing the final step or a history summary.
An all-zero reference still checks the absolute tolerance. A static
displacement is checked in its original units and sign.

## Notes

- For static analyses with time series, Strut uses normalized pseudoTime `t = (step + 1) / steps` (static_linear uses `t = 1.0`).
- Validation parity tests run only cases with `"enabled": true` by default (`STRUT_RUN_ALL_CASES=1` includes disabled cases). `STRUT_FORCE_CASE=1` forces a disabled case in `scripts/run_case.py`.
- Recorder entries may set `"parity": false` to generate outputs but exclude that recorder from parity checks.
- Benchmarks run all `"enabled": true` validation cases by default; `--include-disabled` adds disabled cases too.
- OpenSees reference outputs are cached by JSON content hash in `tests/validation/<case>/reference/.ref_hash`. Set `STRUT_REFRESH_REFERENCE=1` to regenerate.
- Benchmarks use `scripts/run_benchmarks.py`. The latest run is written to `benchmark/results/` (`benchmark/results-profile/` when `--profile`), and summary snapshots are archived in `benchmark/archive/` (both ignored by git). Runs with `--profile` default to `--no-archive`.
- `scripts/run_benchmarks.py` is compute-only and does not run parity comparisons; run `uv run run_tests.py` first when you need correctness gates.
