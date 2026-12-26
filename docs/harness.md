# Strut Harness

This document describes the parity and benchmark harness used to compare Strut (Mojo) against OpenSees (C++/Tcl).

## Goals

- Canonical model definition in JSON.
- Deterministic conversion to Tcl for OpenSees.
- Consistent, machine-readable outputs for comparison.
- Repeatable benchmarks with stored results.

The [parity coverage inventory](parity-coverage.md) lists the validation cases and the behavior they exercise.

## OpenSeesPy drop-in parity

The Python scripts in `tests/fixtures/openseespy/` cover static and cyclic
analysis, fibers and beam integration, transient and modal analysis, constraints,
queries, errors, and recorder lifecycle. Each file can run standalone with
OpenSeesPy. It imports `openseespy.opensees as ops` only when `ops` is absent
from its globals. The harness uses that hook to inject a recording proxy around
the selected backend via `runpy.run_path`.

Each case runs in a fresh Python subprocess in a temporary working directory.
The harness copies the contents of `tests/fixtures/openseespy/data/<case>/`
there before running the script. To run a standalone script with relative
inputs, start it from a directory containing that input tree's contents. The
oracle collects recorder files after the subprocess exits, including files left
open at script completion.

References come from the pinned dev dependency `openseespy==3.8.0.0` (engine
3.8.0). The Linux wheel imported with CPython 3.12.15 on this machine without
additional system packages or library path configuration. The wheel ships its
BLAS, LAPACK, and Fortran runtime libraries.

```sh
uv run python scripts/build_mojo_solver.py --python
uv run scripts/setup_reference_data.py install --fixtures-only
uv run python scripts/generate_openseespy_references.py
uv run python scripts/generate_openseespy_references.py elastic_truss
uv run python tests/validation/openseespy_oracle.py elastic_truss --backend strut.opensees --compare
uv run pytest -q -rs tests/validation/test_openseespy_parity.py
```

Set `STRUT_LAPACK_LIBRARY` before starting Strut to use a particular LP64
LAPACK shared library. For frame models this also selects OpenSees's order
of operations for the supported beam and band solves. In particular, the
2D force and P-Delta displacement beams sum individual fiber contributions
in input order. The native path combines fibers at the same depth and uses
SIMD reductions. The two paths can diverge after yielding.

The Tcl parity harness sets this variable to the pinned OpenBLAS library.
The default benchmarks use the native frame path. The Python documentation
parity suite uses the Netlib
3.9 BLAS and LAPACK shared libraries to match OpenSeesPy. Set the library
search path to include the corresponding Netlib BLAS directory when running
an independent comparison.

Use `--backend openseespy.opensees --compare` to check a regenerated case.
Record behavior that only the wheel shows in
[openseespy-bugs.md](openseespy-bugs.md).
Add `--output <directory>` to retain the call trace and recorder files. The
committed `references/<case>.json` holds an array with one object per call.
Each object has `name`, `args`, and either `return` or `exception`.
`kwargs` appears when supplied. Exceptions store their qualified `type`
and `message`. JSON preserves Python scalar and list types, and explicit
type tags preserve tuples, dictionaries, and NumPy scalars. Recorder files
under `references/<case>/` retain the original relative paths. Git does not
track the `.out` recorder files. Each case's `out-sha256.json` records their
SHA-256 digests. When a file is missing or its digest differs, the oracle
reruns the case under the pinned wheel and writes the file. The rerun fails
unless its output matches the recorded digest.

The comparison checks call order, argument and result types, integer and string
values, exception identity and text, and floating-point values. It uses the Tcl
parity tolerances and numeric recorder table comparison. Direct eigenvector
queries compare each component with one shared sign per mode and eigensolve.
ARPACK, fullGenLapack, and the Strut eigensolver can choose either sign for
the same mode shape. Stdout and stderr are
available as failure diagnostics. The default `run_tests.py` builds the
extension and runs this suite. Direct pytest
runs skip Strut comparisons if the extension is unavailable.

Reference setup also fetches the pinned OpenSeesPyDoc examples. The worker
runs the published Python files in a temporary workspace with their sibling
inputs. An import proxy records calls from both the driver and its helpers.
The inventory lists every script, expected failure, and harness adaptation. [Documentation example inventory](openseespy-examples-inventory.md)

The default regeneration command includes the documentation cases with
stored references. Example4a–4d, PM4Sand cyclic calibration and the nonlinear
MDOF and SDOF cases capture a fresh reference during each default run. CI
runs the Python and Tcl parity suites across both shards. The serial job
checks the pinned errors for the withdrawn FRP material
and the RotD script. It deselects the seven opt-in examples and fails on
unexpected skips. A separate MPICH job runs the explicit source truss and
both documentation trusses on two ranks. Run an opt-in case with
`STRUT_RUN_ALL_CASES=1 uv run pytest tests/validation/test_openseespy_parity.py -k <case>`. It captures a native
reference in the test workspace. `run_tests.py --all` passes the same
switch. `scripts/run_python_benchmarks.py` runs the passing cases and scaled
CPU models in fresh processes and checks each sample against the oracle.
[Python benchmark method and results](../benchmark/README.md#python-openseespy-drop-in)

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
  - `Steel01` accepts `Fy`, `E0`, and `b`, with optional isotropic hardening parameters `a1`, `a2`, `a3`, and `a4`. Tcl supplies all four together. The JSON defaults are `0`, `1`, `0`, and `1`, respectively. Envelope shifts take effect after the reversal trial is committed.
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
  - `ViscoelasticGap` takes `K`, `C`, and `gap`. OpenSees converts a positive gap to a negative gap. The material applies its spring and rate-dependent forces while the gap is closed.
  - `ViscousDamper` takes `K`, `C`, and `alpha`, with optional `LGap` and integration controls `NM`, `RelTol`, `AbsTol`, and `MaxHalf`.
  - `BilinearOilDamper` takes `K` and `C`. Optional `Fr` and `p` default to one, and `LGap` defaults to zero. The optional integration controls `NM`, `RelTol`, `AbsTol`, and `MaxHalf` default to 1, 1e-6, 1e-10, and 15.
  - `Maxwell` takes `K`, `C`, `alpha`, and `L`. Boolean `returnD` enables the OpenSees damping tangent option.
  - `Hertzdamp` takes `Kh`, `xiNorm`, and `gap`. Its optional compression exponent `n` defaults to 1.5.
  - `CoulombDamper` takes `Tangent` and `FrictionForce`. Optional `tol` and `numFlipped` default to 1e-6 and 2. The optional `method` is 1 by default, 2 for Tcl `-reduceFc`, or 3 for Tcl `-dampOutTangent` with the specified `dampOutTangent`.
  - `Damper` takes the base material tag as `params.material`. It passes the current strain rate to that material as strain and uses its stress as the damping force.
  - `ElasticBilin` takes `E1P`, `E2P`, and `eps2P`, plus the optional group `E1N`, `E2N`, and `eps2N`. The Tcl alias `ElasticBilinear` uses the same schema.
  - `Pinching4` takes `params.values` in OpenSees argument order, with 27 values for symmetric or 38 values for asymmetric behavior. Set `params.damage` to `cycle` or `energy`.
  - `BarSlip` takes `params.values` as ten numbers in OpenSees order, `fc fy Es fu Eh db ld nb width depth`. Set `params.bond` to `strong` or `weak`, and `params.location` to `beamtop`, `beambottom`, or `column`. The optional pair `params.damage` and `params.unit` selects one of `nodamage`, `damage1`, and `damage2`, with units `mpa`, `psi`, `pa`, `psf`, `ksi`, or `ksf`.
  - `ReinforcingSteel` takes the six base OpenSees numbers in `params.values`. When Tcl options are present the builder appends the buckling model (0, 1 for Gomes–Appleton, 2 for Dhakal–Maekawa), slenderness, buckling coefficient, reduction and residual fraction, the three fatigue numbers, the three Menegotto–Pinto numbers, and the two isotropic hardening numbers.
  - `ConfinedConcrete01` takes `params.args` as an ordered list of section, options, and numeric values following the material tag. For example, `["S1", 35, 30000, "-epscu", 0.02, "-varub", 300, 10, 90, 420, 200000, 0.01, 12, 20]`. The section geometry controls the number of lengths. Optional transverse reinforcement, wrapping, and envelope settings follow the OpenSees order.
  - `Concrete04` takes `fpc`, `epsc0`, `epscu` and `Ec`, with optional `ft` and `etu` as a pair. The optional terminal tensile stress ratio `beta` defaults to `0.1`.
  - `Concrete06` takes `fc`, `eo`, `r`, `k`, `alphaC`, `fcr`, `ecr`, `b` and `alphaT`.
  - `Concrete07` takes `fpc`, `epsc0`, `Ec`, `fpt`, `epst0`, `xcrp`, `xcrn`, and `r`. The compression peak stress and strain are treated as negative magnitudes.
  - `Steel4` uses 25 normalized `params.values` entries. They contain yield stress and elastic modulus, four kinematic numbers for each direction, five positive and four negative isotropic numbers, two ultimate-strength numbers for each direction, memory size, and initial stress.
  - `SteelMP` takes `Fy`, `E0`, and `b`. The optional parameters `R0`, `cR1`, `cR2`, `a1`, and `a2` default to 20, 18.5, 0.15, 0, and 0. Tcl supplies these five as a group.
  - `SteelBRB` takes `E`, `sigmaY0`, `sigmaY_T`, `alpha_T`, `beta_T`, `delta_T`, `sigmaY_C`, `alpha_C`, `beta_C`, and `delta_C`. The local Newton tolerance `Tol` defaults to `1e-14`.
  - `Steel02Fatigue` takes 9, 12, 16, or 17 numbers in `params.values`. All forms start with `Fy E0 b`. The 12-, 16-, and 17-value forms then include `R0 cR1 cR2`. The 16- and 17-value forms next include `a1 a2 a3 a4`. The fatigue group `Cd Cf alpha beta minStrain maxStrain` follows. The 17-value form ends with initial stress. This is the order used by the OpenSees constructor.
  - `BoucWen` takes `alpha`, `k0`, `n`, `gamma`, `beta`, `A0`, `deltaA`, `deltaNu` and `deltaEta`. Optional `tolerance` and `maxIterations` default to `1e-8` and `20`.
  - `SelfCentering` takes `k1`, `k2`, `ActF` and `beta`. The optional slip deformation `SlipDef`, bearing deformation `BearDef`, and bearing stiffness ratio `rBear` default to zero.
  - `HystereticSM` uses normalized `params.values` with seven force-deformation pairs in each direction, oriented as magnitudes. The final nine entries are the two pinch ratios, the two damage coefficients, `beta`, the two envelope degradation coefficients, and the two yield rotations as magnitudes. The native Tcl front end expands shorter envelopes using the OpenSees interpolation points and supports the symmetric, asymmetric, and XY-order forms. The limit-state recorder flags and input-printing flags produce unsupported-option errors.
  - `Bilin02` takes 23 or 24 numeric arguments in OpenSees order in `params.values`. The optional final value is `nFactor`.
  - `IMKBilin` takes the 21 numeric parameters in OpenSees order in `params.values`.
  - `IMKPinching` takes the 25 numeric parameters in OpenSees order in `params.values`.
  - `ModIMKPinching` takes 26 or 27 numeric arguments in OpenSees order in `params.values`. The optional final value is `nFactor`.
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
  - `tri6n` requires `ndm=2`, `ndf=2`, `thickness`, a `formulation` of `PlaneStress` or `PlaneStrain`, and a `material` tag. The six `nodes` list the three corners and then midsides 1–2, 2–3, 3–1. The optional `pressure`, `rho`, `body_x`, and `body_y` fields map to the complete Tcl load group. The element uses three Gauss points and lumped mass.
  - `FourNodeTetrahedron` and `TenNodeTetrahedron` require `ndm=3`, `ndf=3`, a 3D `material` tag, and the corresponding number of `nodes`. Ten-node connectivity lists the corners first and midsides in the order 1–2, 2–3, 3–1, 1–4, 3–4, 2–4. Optional `body_x`, `body_y`, and `body_z` specify body force per unit volume.
  - `ASDShellT3` requires `ndm=3`, `ndf=6`, three corner `nodes`, and a shell `section`. Set `geomTransf` to `Corotational` for a rotating frame. Optional `local_x` supplies the three components of the section axis. The `reduced_integration` and `nonlinear_drilling` booleans map to the Tcl switches of the same purpose. Nonlinear drilling is used with reduced integration. An optional `damp` tag enables a top-level `dampings` entry of type `SecStif` with `id`, `beta`, and optional `activate_time`, `deactivate_time`, and `factor_time_series` fields.
  - `ShellNLDKGT` requires `ndm=3` and `ndf=6`. Supply `id`, `type: "ShellNLDKGT"`, `section`, and three corner `nodes`. The element updates its frame from the trial positions and retains four independent section histories.
  - `ShellMITC9` requires `ndm=3` and `ndf=6`. Supply `id`, `type: "ShellMITC9"`, `section`, and nine `nodes` in OpenSees order (four corners, the four successive edge midpoints, then the center). The element uses nine Gauss points with independent layered section histories and consistent translational mass.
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
  - `MVLEM_3D` uses the `MVLEM` fiber and shear fields with four 3D, 6-DOF nodes, ordered bottom left, bottom right, top right, top left. Optional `c`, `thickness_modifier`, `poisson`, and `density` correspond to Tcl `-CoR`, `-ThickMod`, `-Poisson`, and `-Density`, with defaults 0.4, 0.63, 0.25, and 0. The `element_force` recorder maps to Tcl `forceG`. Its columns use the internal order bottom left, bottom right, top left, top right. The optional density produces four lumped translational masses transformed by the wall frame. The `mvlem_wall_response` recorder takes `elements` and a `response` of `curvature`, `fiber_strain`, `fiber_stress_concrete`, `fiber_stress_steel`, `sheardef`, or `shear_force_deformation`.
  - `SFI_MVLEM_3D` uses the same corner order and the same `c`, `thickness_modifier`, `poisson`, and `density` options as `MVLEM_3D`. Supply `panels` with `width`, `thickness`, and an FSAM `material` tag for each panel. Each panel adds one internal transverse DOF. The optional `elastic_modulus` maps to Tcl `-Eave`. Positive values override the area-weighted concrete modulus used by the elastic plate and horizontal beams. Use `sfi_wall_response` for curvature, shear deformation, and the FSAM panel outputs, and `element_force` for the 24 corner forces.
  - `tri31` uses three counterclockwise nodes, `thickness`, `material` referencing an `ElasticIsotropic` material, and `formulation: "PlaneStress" | "PlaneStrain"`. Its supported Tcl form takes no optional element pressure, density override, or body-force arguments.
  - The direct Tcl reader supports `quadUP`, `9_4_QuadUP`, `SSPquadUP`, `bbarQuadUP`, `brickUP`, `bbarBrickUP`, `20_8_BrickUP`, and `SSPbrickUP` in transient analyses. Corner node velocity on DOF 3 in 2D or DOF 4 in 3D gives pore pressure. The five midside and center nodes of `9_4_QuadUP` have translational DOFs only.
  - `SSPquadUP` connects four counterclockwise 2D nodes with three DOFs each. Its required fields after `nodes` are `material`, `thickness`, `fluid_bulk`, `fluid_density`, `perm_x`, `perm_y`, `void_ratio`, and `stabilization`, in Tcl order. Tcl optionally takes `body_x` and `body_y`, followed by all four of `pressure_upper`, `pressure_lower`, `pressure_left`, and `pressure_right`. These optional fields default to zero. Use `stress` or `strain` on the element's single material point, or `stress2D3` and `strain2D3` for the three plane-strain components. Use `hPerm` or `vPerm` for permeability updates. The Tcl parameters `b1`, `b2`, `pressureUpperSide`, `pressureLowerSide`, `pressureLeftSide`, and `pressureRightSide` map to stage `quad_up_parameter_updates` entries with `element`, `parameter`, and `value` fields. A `selfWeight` element load takes `factor_x` and `factor_y`, plus an optional `factor_z`. The active pattern scales these factors before they multiply the element's body accelerations.
  - `bbarQuadUP` uses the `quadUP` JSON fields and Tcl argument order. It uses volume-averaged solid gradients for the volumetric strain and displacement–pressure coupling. The fluid permeability and body-force terms use the corresponding modified gradients. The element supports `selfWeight`, `hPerm` and `vPerm`, and the `pressure` and `rho` parameters in stage `quad_up_parameter_updates`. The latter updates fluid density.
  - `brickUP` connects eight 3D nodes with four DOFs each. Its required fields after `nodes` are `material`, `fluid_bulk`, `fluid_density`, `perm_x`, `perm_y`, and `perm_z`, in Tcl order. Optional `body_x`, `body_y`, and `body_z` default to zero. `lumped_mass: true` emits `-lumped` and row-sum lumps both solid mass and fluid compressibility. Use `material point stress` or `material point strain` with points numbered 1–8. The element supports `selfWeight` with three axis factors. Tcl `hPerm` and `xPerm` update X, `vPerm` updates Y and Z, and `yPerm` and `zPerm` both update Y.
  - `bbarBrickUP` shares the `brickUP` argument order, JSON fields, and mass options. It uses volume-averaged solid gradients for volumetric strain and solid–fluid coupling. Its fluid terms use modified pressure gradients. The Tcl `hPerm` and `vPerm` parameters update X and Y plus Z, respectively.
  - `20_8_BrickUP` follows the `brickUP` argument order with 20 nodes and consistent mass. The first eight entries are the corner nodes with four DOFs. The next 12 are midside nodes with three DOFs, ordered along the four lower edges, four upper edges, and four vertical edges. The solid uses 27 integration points and the pressure and coupling matrices use eight. Material recorders take point numbers 1–27. Tcl `hPerm` updates X and `vPerm` updates Y and Z.
  - `ASDAbsorbingBoundary2D` connects four 2D nodes and takes `G`, `v`, `rho`, `thickness`, and `boundary` in Tcl order. Boundary flags are `B`, `L`, and `R` and may be combined at a corner. Bottom boundaries accept optional `fx` and `fy` velocity time-series tags. The element begins with gravity-stage penalty constraints. A staged `asd_boundary_updates` entry with `element`, `parameter` equal to `stage`, and `value` equal to one switches to the absorbing stage and retains the gravity reactions. The other supported parameters are `G`, `v`, and `rho`.
  - `ASDAbsorbingBoundary3D` connects eight 3D nodes in standard brick order. It takes `G`, `v`, `rho`, and `boundary` in Tcl order. Use `B` for bottom, `L`/`R` for left/right, and `F`/`K` for front/back. The flags combine at edges and bottom corners. Bottom boundaries accept optional `fx`, `fy`, and `fz` velocity time-series tags. Stage-1 activation and element property changes use the same `asd_boundary_updates` as the 2D element.
  - Both ASD absorbing boundaries accept `asd_response` element recorders for `stage`, `G`, `v`, `rho`, and `E`.
  - `PML2D` has four nodes with five DOFs each, two displacements and three stress variables. The eleven `properties` values are Young's modulus, Poisson ratio, density, element type, layer thickness, stretching exponent, reflection coefficient, regular-domain half-width and depth, and mass- and stiffness-proportional damping. The pinned Tcl command is `PML`. `PML2D_12` uses the same properties with four two-DOF displacement nodes and a fifth node carrying twelve stress DOFs.
  - `PML2D_3` and `PML2D_5` connect four two-DOF corner nodes and a stress node at the upper-right corner. Their canonical `properties` contain Young's modulus, Poisson ratio, density, horizontal and vertical layer thickness, regular-domain half-width and depth, characteristic-length coefficient, reflection coefficient, and wave speed. The last three Tcl values default to `1.25`, `0.001`, and the material shear-wave speed.
  - `PML2DVISCOUS` uses the `PML2D` layout and a `newmark` array containing `eta`, `beta`, and `gamma`. The pinned Tcl command is `PMLVISCOUS`, with those three values preceding the eleven properties.
  - `PML3DVISCOUS` and its Strut alias `PML3D` use eight nine-DOF brick nodes, an `ElasticIsotropic` `material` tag, and layer `thickness`. `mesh` is `General` with six `geometry` values for the reference point and stretching normal, or `Box` with the box's surface center and three dimensions. Optional fields `newmark`, `wave_speed`, `exponent`, `reflection`, and `stretch` correspond to Tcl `-Newmark`, `-Cp`, `-m`, `-R`, and `-alphabeta`. The four `newmark` values are `gamma`, `beta`, `eta`, and `keisi`. The two `stretch` values override calculated alpha and beta. In the pinned Tcl binary both `PML` and `PMLVISCOUS` select this 3D formulation. The viscous PML histories use displacement-form Newmark analysis.
  - `LysmerTriangle` connects three 3D nodes with three translation DOFs each. It takes `rho`, `vp`, and `vs`, then optional `length` and `stage`, in Tcl order. Zero or omitted length uses the mean side length. Stages 0, 1, 2, and 3 select the damping tangent, spring tangent, both tangents, and a damping tangent with the stored spring reaction, respectively. Stage `lysmer_updates` entries take `element`, `parameter`, and `value` fields for Tcl `stage`, `rho`, `Vp`, or `Vs`. The pinned Tcl executable accepts `-LysmerVelocityLoader` without applying a load.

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
    - The JSON and Tcl front ends build the same typed constraint representation.
    - Native runtime storage keeps this external JSON schema unchanged and normalizes `matrix` into fixed-size internal coefficient rows.
    - Supported OpenSees forms:
      - `ndm=3`, `ndf=6`
      - `ndm=2`, `ndf=3`
    - Canonical DOF mappings built by the front end:
      - 3D `perp_dirn=3` -> `constrained_dofs = retained_dofs = [1, 2, 6]`
      - 3D `perp_dirn=2` -> `constrained_dofs = retained_dofs = [1, 3, 5]`
      - 3D `perp_dirn=1` -> `constrained_dofs = retained_dofs = [2, 3, 4]`
      - 2D `perp_dirn=3` -> `constrained_dofs = retained_dofs = [1, 2, 3]`
      - 2D `perp_dirn=1` -> `constrained_dofs = retained_dofs = [1]`
      - 2D `perp_dirn=2` -> `constrained_dofs = retained_dofs = [2]`
    - `dx`, `dy`, and `dz` are retained as canonical constraint fields for diagnostics and parity work.
- `time_series`: list of `{ type, tag, ... }` (optional; top-level)
  - `Constant`: `{ tag, factor? }`
  - `Linear`: `{ tag, factor? }`
  - `Path`: `{ tag, values | values_path | path, dt? | time?, factor?, use_last? }`
    - `values_path`/`path` may be absolute or relative to the case JSON location.
  - `PathFile` (alias): same fields as `Path`, emitted/evaluated as `Path`.
  - `ContinuousMotion` (Strut JSON only) accepts `{ tag, coefficients, start_time?, factor? }` from [ContinuousGroundMotion.time_series](setup.md#sampling-one-synthetic-motion-at-multiple-resolutions). Use `Path` for Tcl export.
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
    - Displacement control: `{ type: "DisplacementControl", node, dof, du? | targets?, num_iter?, min_du?, max_du?, initial_tangent?, signed_bounds?, cutback?, max_cutbacks? }`. `initial_tangent` uses the initial stiffness for the predictor. With `signed_bounds`, the adaptive displacement increment is clamped to the signed interval `[min_du, max_du]`. The native Tcl front end sets this when it reads the positional adaptive arguments.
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
  - `ModifiedNewton` takes `algorithm_options.factorOnce` (default false) with the current tangent. A staged case can set `resume_modified_newton: true` on a stage to carry the previous stage's tangent and algorithm state forward. Set `reset_modified_newton_system: true` on a resumed stage when the linear system is replaced, or resized in a way that zeroes its matrix, while the algorithm is retained.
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
  - Shell global resisting forces use `element_force`. Tcl accepts `globalForce` and `force`.
  - Shell section resultants and deformations use `quad_stress` and `quad_strain`
    with a one-based `integration_point`. Tcl uses `section N forces` and
    `section N deformations`. The bulk Tcl `stresses` and `strains` responses
    use `integration_point: 0`. ShellMITC9 requires a point-specific response
    because its bulk recorder changes vector size in OpenSees.
  - Set the one-based `shell_fiber` field on a point-specific shell recorder
    for PlateRebar layers in LayeredShell and elastic isotropic PlateFiber
    sections. Tcl uses `section N fiber M stress` or `section N fiber M strain`.
  - In staged cases, `start_stage` optionally sets the zero-based index at
    which a recorder starts collecting output.
- `parity_mode`: `"step"` (default), `"max_abs"`, or `"response"` (optional; top-level)
  - `step`: compare every static and transient step. Set `parity_history` to `false` for a final-step-only static comparison.
  - `max_abs`: compare component-wise peak absolute response across the full history.
- `benchmark_size`: `"small" | "medium" | "large"` (optional; top-level benchmark/plot override)
- `benchmark_skip`: reason string (optional; direct Tcl manifests). The benchmark runner leaves the case out and logs the reason. The parity suite still runs it.

Current limitation: `forceBeamColumn2d`/`dispBeamColumn2d` support is currently limited to:
- `geomTransf: Linear | PDelta`
- `integration: Lobatto | Legendre | Radau`
- `num_int_pts`: scheme-valid (`Lobatto >= 2`, `Legendre >= 1`, `Radau >= 1`)
- `analysis.type: static_linear | static_nonlinear | transient_nonlinear | staged`

The 2D Tcl `beamWithHinges` command uses the six-point HingeRadau rule.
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
- For a uniaxial fiber section in a 2D or 3D force-based beam, use the `section_fiber_stress_strain` recorder with `fiber_y`, `fiber_material`, and, for 3D, `fiber_z` (defaults to zero). It writes committed stress and strain for the nearest fiber with the specified material, in that order, and maps to Tcl `section N fiber y z matTag stressStrain`.

### ElasticTimoshenkoBeam

Use an `elasticBeamColumn2d` or `elasticBeamColumn3d` element with the
corresponding elastic section type. Set `timoshenko: true` in the section
`params` and supply `G`, `shear_rigidity_y` (`G * Avy`), and in 3D
`shear_rigidity_z` (`G * Avz`). Set `timoshenko_geom_nonlinear: true` for
Tcl's `-geomNonlinear` option. The native Tcl front end accepts explicit properties
and references to elastic sections. The exporter emits explicit properties.
The 3D explicit form uses the pinned Tcl binary's order
`E G A J Iy Iz Avy Avz`.

Nodal loads, `beamUniform` element loads, global and local end forces, and
lumped or consistent mass (`rho` and `cMass` on the element) are supported.

### elasticForceBeamColumn

Use a `forceBeamColumn2d` or `forceBeamColumn3d` element with
`elastic_force: true` in the section's `params`. The Tcl front end accepts
a tagged beam integration rule, inline integration, and the legacy
point-count syntax. A generated section can refer to elastic and fiber
sections through `mixed_sections` in integration order. Elastic
sections can include shear rigidity. OpenSees uses initial section
flexibility for the element response and updates each actual section's
material state for its recorder response. Element mass (`rho`) is
lumped. OpenSees accepts `-cmass` and still returns lumped mass.

### mixedBeamColumn

Use a `forceBeamColumn2d` or `forceBeamColumn3d` element with
`mixed_elastic: true` in the matching elastic section's `params`, or
`mixed_fiber: true` in the matching fiber section's `params`.
The Tcl form uses a tagged `beamIntegration` rule with sections without
shear. A generated fiber section with `mixed_sections` lists the section
tags for nonuniform rules, in integration order. Elastic and fiber
sections may be mixed at different points. The Tcl spelling for the
canonical `NewtonCotes` rule is `NewtoCotes`. `Trapezoidal`,
`CompositeSimpson`, and the custom rules registered by the pinned
OpenSees Tcl dispatcher are also supported. The Tcl builder stores custom
rules as `integration: "Custom"` and places the locations, weights,
length-dependent location terms, and original Tcl parameters in the
generated section.

External coordinate transformations support PDelta and Corotational
response. Set `mixed_geom_nonlinear: true` for internal
`-geomNonlinear`. Set `doRayleigh: false` on the element to exclude its
mass and stiffness from Rayleigh damping.

### zeroLengthND

Use `{type: "zeroLengthND", id, nodes: [i, j], material}` with a compatible
nD material. The element takes plane-strain material in 2D with three DOFs
per node and three-dimensional material in 3D with six DOFs per node.
Set `uniaxial_material` for Tcl's optional uniaxial tag. Set `orient.x`
and `orient.y` for Tcl's six-value `-orient` option. The global force
recorder reports both nodes' force vectors in DOF order. Tcl
`recorder Element ... material stress|strain|tangent` records the nD
material directly. If the nD material declines a response, OpenSees
and Strut query the optional uniaxial spring. This includes
`material stressStrain` and `material energy` for the elastic-perfectly
plastic spring. Use `type: "continuum_response"`, `response: "material"`,
and `material_response` for JSON recorders. Soil stress output can set
`stress_components` for the optional Tcl stress width.

### beamColumnJoint

Use `{type: "beamColumnJoint", id, nodes: [n1, n2, n3, n4], joint_materials}`.
Supply the 13 uniaxial material tags in Tcl command order. The node pairs
`n1–n3` and `n2–n4` define the panel height and width. The optional
`height_factor` and `width_factor` default to `1`. OpenSees applies them
to the 2D kinematic interpolation and scales the corresponding bar-slip
spring rows in 3D. The element condenses four internal displacement DOFs.
Use nodal reaction recorders for the joint's global forces in the Tcl harness.
Joint outputs include `externalDisplacement`, `internalDisplacement`,
`deformation`, and the named spring responses. JSON uses
`type: "continuum_response"` with `response` set to the Tcl response.
For a named spring also supply its one-based `component` and
`material_response`.

### Joint2D

Use `{type: "Joint2D", id, nodes: [n1, n2, n3, n4], center_node, joint_materials}`
in a 2D model with three DOFs per exterior node. The opposing arms
`n1–n3` and `n2–n4` must have the same midpoint. Use a fresh node tag for
`center_node`. Supply four end spring tags followed by the panel spring
tag. An end tag of `0` constrains its rotation. An optional four-entry
`center_fix` array sets the fixities of the generated center's translations
and two rotations in that order.

Static analyses with Transformation support `large_displacement` modes
`0`, `1`, and `2`. Modes `1` and `2` update the arm geometry from
the previous step. Mode `2` also projects trial arm lengths. Record all
four generated center DOFs with `internalNode`. Other joint outputs
include `jointSize`, `moment`, `deformation`, `deformationANDforce`,
`stiffness`, `plasticRotation`, `damage`, `energy`, and individual
spring responses. Use `type: "continuum_response"` and a one-based
`component` with `material_response` for a spring recorder.

For full Tcl damage syntax, place five damage tags after `-damage`.
The converted element's `joint_damage` contains five entries in spring
order. Each entry is null or contains `model`, `parameters`, and (for
NormalizedPeak) `measure`. Supported models are NormalizedPeak,
ParkAng, HystereticEnergy, and Mehanny. The short syntax reproduces
OpenSees' zero damage history.

### PM4Sand plane-strain material

Use `{"id": 1, "type": "PM4Sand", "params": {"values": [0.55, 500, 0.5, 1.8]}}`.
The four required values are `Dr G0 hpo rho`. Append any prefix of the
OpenSees optional arguments in constructor order:
`P_atm h0 emax emin nb nd Ado z_max cz ce phi_cv nu Cgd C_DR Ckaf Q R m Fsed_min p_sdeo IntScheme TanType TolF TolR`.
Use `quad` in plane strain, `SSPquad` in plane strain, `quadUP`, or
`9_4_QuadUP`.

In a staged analysis, `nd_material_parameters` applies PM4Sand updates
in order at the start of the stage. Use `{"material": 1, "name":
"updateMaterialStage", "value": 1}` to select the class-wide stage.
Stage 0 is elastic. Nonzero stages select elastoplastic response.
The `material_stages` field also supports a class-wide stage selection
before those ordered updates. For example, `{"element": 1, "material": 1,
"name": "FirstCall", "value": 0}` initializes the integration points from
their committed effective stress. An optional one-based `point` selects a
material point on `quad`, `quadUP`, or `9_4_QuadUP`. Omitting it updates
all points in the selected element.

### ManzariDafalias soil material

Use `"type": "ManzariDafalias"` and place its numerical constructor
arguments in `params.values`. The required values, in order, are
`G0 nu e_init Mc c lambda_c e0 ksi P_atm m h0 Ch nb A0 nd z_max cz rho`.
Optional values are `IntScheme TanType JacoType TolF TolR`, with defaults
`1 0 1 1e-7 1e-7`. The element selects the plane-strain or 3D form.
Use the plane-strain quadrilaterals listed for PM4Sand or a 3D
`stdBrick` or `SSPbrickUP`.

Staged analyses use the same ordered `nd_material_parameters` format.
`updateMaterialStage` applies a class-wide stage and runs the
elastic-to-plastic initialization on the first element that accepts the
material tag. `materialState` can run initialization at an element or
point selected by `setParameter` where the element accepts that command.
Other element updates include `IntegrationScheme`, `Jacobian`,
`refShearModulus`, `ShearModulus`, `poissonRatio`, `voidRatio`, and
`stressCorrection`.

### PressureDependMultiYield03 soil material

Use `"type": "PressureDependMultiYield03"` with the following named
fields in `params`, listed in Tcl argument order.

| Tcl arguments | JSON fields |
| --- | --- |
| `nd rho refShearModul refBulkModul` | `nd rho G K` |
| `frictionAng peakShearStra refPress pressDependCoe phaseTransformAngle` | `friction_angle peak_shear_strain reference_pressure pressure_exponent phase_angle` |
| `mType ca cb cc cd ce` | `stress_path contraction contraction2 contraction3 contraction4 contraction5` |
| `da db dc` | `dilate1 dilate2 dilate3` |

Stress paths 0, 1, and 2 select triaxial compression, triaxial extension,
and simple shear surface calibration. The optional `yield_surfaces`
defaults to 20. To supply the modulus reduction curve, provide
`reduction_curve` as alternating strain and G/Gmax values and set
`yield_surfaces` to the point count. Other optional fields are
`liquefy1`, `liquefy2`, `atmospheric_pressure`, and `cohesion`. Their
defaults are 1.0, 0.0, 101.0, and 1.73.

Use `material_stages` for stage changes and `nd_material_parameters` for
element-targeted `shearModulus`, `bulkModulus`, `frictionAngle`, and
`cohesion` updates. These updates change material properties shared by the
tag. The strength updates also rebuild the selected points' yield surfaces.

### PM4Silt plane-strain material

Use `"type": "PM4Silt"` with the numerical constructor arguments in
`params.values`. The required values are `Su Su_rate G0 hpo rho`.
Append any prefix of the optional OpenSees arguments
`Fsu P_atm nu nG h0 e_init lambda phi_cv nb_wet nb_dry nd Ado ru_max z_max Cz Ce Cgd Ckaf m CG_consol IntScheme TanType TolF TolR`.
Use the plane-strain quadrilaterals listed for PM4Sand.

The `nd_material_parameters` format is the same as PM4Sand. The stage
is shared among PM4Silt points in the domain. Apply `FirstCall` after
elastic confinement to initialize the pressure-dependent strength
surface from the committed effective stress. Element-targeted
parameters include `IntegrationScheme`, `refShearModulus`, `ShearModulus`,
`poissonRatio`, `voidRatio`, `PostShake`, and `Su_factor`.

### SAniSandMS soil material

Use `"type": "SAniSandMS"` with the OpenSees constructor arguments in
`params.values`. Its 19 required values are
`G0 nu e_init Mc c lambda_c e0 ksi P_atm m h0 Ch nb A0 nd zeta mu0 beta rho`.
Optional arguments are `IntScheme TanType JacoType TolF TolR`.
The pinned Tcl factory defaults to `3 2 1 1e-7 1e-7` and drops some
optional tolerance values. The element selects the plane-strain or 3D
form. The element choices are the same as for ManzariDafalias.

Use `nd_material_parameters` for class-wide `updateMaterialStage` and
`materialState` and for element-targeted `IntegrationScheme`, `Jacobian`,
`refShearModulus`, `ShearModulus`, `poissonRatio`, and `voidRatio`.
Stage 0 is elastic. The default plastic integration uses an adaptive
six-stage Runge–Kutta scheme and tracks the center and radius of the
memory surface. OpenSees does not implement the implicit or subdivided
schemes for this material.

### stressDensity plane-strain material

Use `"type": "stressDensity"` with the numerical arguments in
`params.values`. The pinned Tcl factory accepts the `stressDensity` and
`StressDensity` spellings. Its 17 mandatory arguments are
`rho eNot A n nu a1 b1 a2 b2 a3 b3 fd muNot muCyc sc M patm`.
Append all nine optional arguments `ssl1 ssl2 ssl3 ssl4 ssl5 ssl6 ssl7 hsl pmin`
to replace the default steady-state line. The pinned factory creates
plane-strain points for `quad`, `SSPquad`, `quadUP`, and `9_4_QuadUP`.
The [legacy OpenSees material reference](https://opensees.berkeley.edu/wiki/index.php/Stress_Density_Material)
describes this constructor.

Stage 1 enables SDM-UC integration. Other stages use the elastic
tangent. Use `updateMaterialStage` to change the first element that
accepts the parameter, or `setParameter` with `materialState` for
supported element and point selections. `poissonRatio` can also change
at a selected element or material point. In JSON, put these stage
and parameter commands in `nd_material_parameters`.

## Harness Workflow

1. JSON-authored cases use `scripts/json_to_tcl.py` to convert JSON models to deterministic Tcl when OpenSees reference generation is needed.
2. Direct-Tcl cases stage the bundle for both interpreters. Strut builds typed input from the staged Tcl in the solver process. A `direct_tcl_case.json` can set `"tcl_source_version": "3.7.1"` next to `entry_tcl`. Staging converts legacy inline `Series` and `Path` assignments into tagged `timeSeries Path` commands for OpenSees 3.8.0.
3. `scripts/run_case.py` runs native Linux OpenSees to produce reference outputs, then runs Strut on either JSON input or direct Tcl input.
4. `scripts/run_strut_case.py` prepares JSON case inputs and launches Strut. Direct-Tcl cases use the native binary.
5. `scripts/compare_case.py` compares recorder outputs with recorder-specific tolerances. For batch Tcl cases, it reads recorder and geometry metadata from the native binary and comparison settings from the manifest.
6. `uv run run_tests.py` builds the solver, then runs unit, schema, and parity checks.
7. `scripts/run_and_plot_case.py <case.json>` runs a JSON or direct-Tcl case and generates overlay plots for all comparable `.out` files/components.

### Path-sensitive response parity

Use step parity by default. Use response parity when a reproducible change
to the OpenSees numerical path, such as its numberer, solver, or BLAS kernel,
changes the reference after a constitutive threshold. Generate the comparison
reference with the pinned Haswell kernel. Set `parity_mode` to `"response"`
and record the evidence, first differing recorder row, and size of the
difference in `parity_mode_reason`. The harness requires a nonempty reason.

Set `strict_until_step` to the number of leading recorder rows that agree at
the default strict tolerances. The prefix is inclusive and one-based, with
zero available when the first recorded step diverges. Each response recorder
must have a nonempty suffix and the same row count and column layout in both
runs. Use recorders that write every committed step so the row count also
checks step completion. Modal, query, and precomputed envelope outputs keep
their usual strict comparisons.

For each response column, the harness checks running minima and maxima from
the start of the run, the absolute peak, the final value, and the values at
reference reversal rows after the prefix. It also checks every individual
sample after the prefix, including those between reversals. Each difference is scaled by the
full reference history's peak for its group of like components. Response parity
uses the strict comparator's groups, such as beam forces and moments or nodal
translations and rotations. Compatible section-force recorders on the same
beam share peaks across integration points, with axial force grouped
separately from moment and torque. Section-deformation recorders likewise
share peaks for axial strain and for curvature and twist. Each component
still has its own error check.
A recorder without a grouping for its output layout uses each column's own
peak. The default strict absolute tolerance is the minimum scale.
Set `response_load` to a recorder channel to use a common load
driver for the reversal rows. Otherwise each column uses its own reference
turning points. A plateau uses its last row before the direction changes.

Add `response_energy` entries with `displacement` and `force` channels for
each work-conjugate pair. Channels use `{"file": "name.out", "column": 1}`
with one-based response columns. For raw Tcl files, a channel can set
`reference_time_layout` to `"first"` to strip the leading reference time.
Record all paired channels at the same steps. Energy is the signed
trapezoidal sum of force times displacement increment, starting from the
last prefix row when a prefix exists. The difference is scaled by the
sum of absolute reference work increments. The default normalized limit
is 0.001. Ex7 and Ex8 use 0.0001 after the ten strict gravity steps. An explicit `response_tolerance` requires a
`parity_tolerance_reason` and applies only to the response metrics.
Set `STRUT_VERBOSE=1` to see the maximum normalized response error.

For a canonical element with rate-independent response, add
`element_replay` with `elements` and `nodes` listing the selected tags and
`responses` listing element recorder output names. Include one displacement
recorder covering all free DOFs at each selected node. The harness
constructs a fresh model with the selected elements and replays every
recorded displacement through a static single-step penalty stage. It
verifies the applied displacement and checks each selected force or
supported tangent recorder at each step, with a limit of 3e-10 times the
peak magnitude of the whole reference recorder. The optional `steps` limits
replay to an initial rate-independent segment. The cyclic SFI_MVLEM_3D fixture
replays its 85 static steps. Global step comparisons cover all 91 steps,
including six transient steps. Replay
requires a self-contained element model that can start from its original
material definitions. It can reuse the retained node's displacement channels
for equalDOF ties and carry material stage changes into fixed-length stages.
Fixed DOFs stay at zero. Velocity inputs, other multipoint constraints, and
topology changes are outside this replay.
Use force responses that omit inertia and externally applied
element loads.

### Direct-Tcl case manifests

- `entry_tcl` is the repository-relative path to the entry script.
The PlanarTruss verification manifests run the two published domains independently.
Each selects its model through `tcl_prelude` and compares its nodal displacement
and element forces through file recorders.

- `source_url` identifies the published model. Use a versioned URL when the upstream source has a pinned tag or commit.
- `reference` records the publication or model citation when available.
- `reference_zero_fill` selects zero-filled allocations in the pinned
  OpenSees process for examples that read uninitialized material history.
  It leaves the native process and comparison tolerances unchanged.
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
  build. The enabled case also needs the pinned SuperLU build and
  `STRUT_SUPERLU_REUSE_TREE=1`, selected by the Tcl parity runner. This
  reproduces the reference's inaccurate solve after element removal.
  Ordinary runs compute a fresh elimination tree after a resize. For `PressureIndependMultiYield`, the OPS
  parser requires friction angle, reference pressure, and pressure exponent.
  The legacy Tcl parser defaults them to 0, 100, and 0. [Quad parameter routing](https://github.com/OpenSees/OpenSees/blob/v3.8.0/SRC/element/fourNodeQuad/FourNodeQuad.cpp) · [KrylovNewton](https://github.com/OpenSees/OpenSees/blob/v3.8.0/SRC/analysis/algorithm/equiSolnAlgo/KrylovNewton.cpp) · [Tcl material parser](https://github.com/OpenSees/OpenSees/blob/v3.8.0/SRC/material/nD/TclModelBuilderNDMaterialCommand.cpp)

- `MultiYieldSurfaceClay` accepts `nd`, `rho`, `G`, `K`, `cohesion`,
  `peak_shear_strain`, `friction_angle`, `reference_pressure`, `pressure_exponent`,
  and `yield_surfaces`. Use `reduction_curve` for a flat list of strain and
  modulus-ratio pairs. OpenSees creates this material in plastic mode.
  A staged analysis can supply `soil_parameter_updates` entries with `element`,
  `name` (`G`, `K`, or `cohesion`), `value`, and optional one-based
  `point`. Omit `point` to update all integration points of the element.
  The Tcl equivalent is `setParameter -value value -ele tag ?material point? name`.

- `BoundingCamClay` takes `rho`, `C`, `bulk`, `OCR`, `mu_o`, `alpha`,
  `lambda`, `h`, and `m` in Tcl argument order. A staged analysis can set
  `bounding_cam_clay_stage` to 0 for elastic initialization or 1 for plastic
  response. In Tcl this uses `setParameter -value stage -ele tag materialState`.
  For `quad` and `stdBrick`, route the command through an integration point
  with `material point materialState`. The stage is shared across all
  BoundingCamClay instances. The material `state` recorder returns mean
  stress, deviatoric stress invariant, plastic volumetric strain, plastic
  deviatoric strain norm, plastic strain norm, loading radius, and bounding
  radius.

- `J2CyclicBoundingSurface` takes `G`, `K`, `su`, `rho`, `h`, `m`, `h0`,
  `chi`, and `beta` in Tcl argument order. A staged analysis can specify
  `j2_cyclic_bounding_surface_stage` as 0 (elastic), 1 (elastoplastic), or 2
  (viscoelastic). Tcl uses `updateMaterialStage -material tag -stage stage`
  or `setParameter -value stage -ele tag materialState materialTag`.
  Route the latter through `material point` for `quad` and `stdBrick`.

- `PressureDependentElastic3D` takes `E`, `nu`, and `rho`. Optional
  `pressure_exponent`, `reference_pressure`, and `cutoff_pressure` default to
  0.6, 100, and 0.5. It provides three-dimensional copies for `stdBrick` and
  `SSPbrickUP`. The same `soil_parameter_updates` entries support `E`, `nu`
  (or `v`), and `rho`. Use a one-based integration point for a targeted
  `stdBrick` update or omit the point to update the element's copies.

- `CycLiqCP` takes `G0`, `kappa`, `h`, `Mfc`, `dre1`, `Mdc`, `dre2`,
  `rdr`, `eta`, `dir`, and `ein`, with optional `rho` defaulting to 0.
  The default elastic initialization uses `cyc_liq_cp_stage` 0. Use stage 1
  for the plastic response. Tcl sets the shared stage with
  `updateMaterialStage -material tag -stage stage`.

- `CycLiqCPSP` takes `G0`, `kappa`, `h`, `Mfc`, `dre1`, `dre2`,
  `rdr`, `eta`, `dir`, `lamdac`, `ksi`, `e0`, `nb`, `nd`, and
  `ein`, with optional `rho` defaulting to 0. Use `cyc_liq_cpsp_stage` 0
  for pressure-dependent elastic initialization, 1 for plastic response, and
  2 for constant elastic initialization. Tcl sets the shared stage with
  `updateMaterialStage -material tag -stage stage`.

- `FluidSolidPorous` takes `nd`, the underlying `material` tag,
  `bulkModulus`, and optional `atmPressure` (default 101). The wrapper works
  with multi-yield soils of the same dimension and with
  `PressureDependentElastic3D` in three dimensions. It has its own
  `updateMaterialStage` tag. A `combinedBulkModulus` entry in
  `soil_parameter_updates` changes the bulk modulus of all copies of the
  selected wrapper. Tcl uses
  `setParameter -value value -ele elementTag combinedBulkModulus materialTag`.
  A `quad_pressure` recorder returns the committed excess pressure and the
  ratio to the initial minimum normal stress. Regular material stress
  recorders return the effective stress from the underlying soil.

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

In live mode, the Tcl front end opens a typed solver domain in the same
process when an analysis or eigenvalue query first needs it.
Each `analyze` advances the committed domain.
Tcl can inspect nodal displacement, velocity, acceleration and reactions,
element responses, time, and eigenvalues between calls. An unsuccessful
equilibrium iteration returns `-3`. Node and material state and the domain clock
return to the last committed step. Any successful steps in the same call remain
committed. Reading a recorder file during the session publishes its committed
rows on demand. `wipe` closes the domain and flushes its recorders. The next analysis
opens a new domain in the same process.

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
batch Tcl run, a stage carries `resume_static_path: true` when it uses
the same integrator object as the previous stage, and `false` when Tcl
replaced it. Both start at the preceding stage's committed time unless
`start_time` is provided. `refresh_static_reference: true` recomputes the
reference load after a pattern change. Adaptive DisplacementControl retains its step size
and iteration count until Tcl replaces the integrator.

The harness compares Tcl query results in command order within each
response type. Batch Tcl collects the script's model and analysis stages
in a typed input and submits it directly to the engine.

Build another domain with `wipe` before changing nodes, elements or material
definitions after an analysis. Stage commands can change loads, time series and
analysis controls in the current domain.

One-dimensional Tcl models support `truss`, `corotTruss` and `zeroLength`.
The Tcl builder uses the planar assembly with a fixed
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
five Drucker–Prager state values for stdBrick. The B-bar quad returns its
four-component OpenSees material copy in `xx yy zz xy` order. `SSPbrick` uses
direct `stress` and `strain` Tcl responses for its single material point. Tri31
supports a global `force` recorder for its elastic response.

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

For OpenSees, the Tcl recorder writes a space-separated vector per line. The comparator reads every row by default for both static and transient cases.

Tcl `-xml` recorders write response labels and a numeric `Data` block.
Node responses include displacement, velocity, acceleration and reaction.
Element support covers selected truss and 2D elastic beam responses, plus
ASDShellQ4 global forces, layered section forces and elastic isotropic fiber
stresses. Unsupported XML responses report an error. The shell gallery
only queries an eigenvalue before `wipe`, so the recorder tests also compare
metadata and two loaded steps against the pinned executable.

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
round-trip double formatting. For direct Tcl cases, the comparator checks Strut against recorder outputs
from the original script running in pinned OpenSees.

The fixture manifest can override `atol` or `rtol` for the case with
`parity_tolerance`, for a category with `parity_tolerance_by_category`, or for
a recorder type with `parity_tolerance_by_recorder`, in that order of
precedence. Put a `parity_tolerance_reason` string next to any override that
relaxes a default. Include the measured error, the affected response, and
the cause. Time-only OpenSees recorder files use `recorder_time` to check
every timestamp and require exactly one column.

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
- Default validation runs enabled numerical cases and checks the specific diagnostic for direct Tcl inputs with `expected_reference_error`. Those reference checks are strict expected failures. A new reference success fails the test and prompts a parity review. Benchmark-only inputs stay out of the default selection.
- A direct Tcl manifest with `expected_parity_error` runs both engines in the default suite. The comparison must fail with the specified diagnostic on a line of its own. An unexpected pass or a different failure requires review. Keep these cases separate from passing numerical coverage.
- Select an individual case with `uv run run_tests.py --case NAME`. `STRUT_RUN_ALL_CASES=1` includes disabled cases. `STRUT_FORCE_CASE=1` forces a disabled case in `scripts/run_case.py`.
- Recorder entries may set `"parity": false` to generate outputs but exclude that recorder from parity checks.
- Benchmarks run all `"enabled": true` validation cases by default; `--include-disabled` adds disabled cases too.
- The parity runner defaults to `OPENBLAS_CORETYPE=Haswell`, `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` for both engines. Explicit environment settings take precedence. The cache key in `tests/validation/<case>/reference/.ref_hash` includes these settings, the input bundle and the reference runner. Changing the thread count can change the recorded response. Set `STRUT_REFRESH_REFERENCE=1` to regenerate.
- Benchmarks use `scripts/run_benchmarks.py`. Wall-time results go to `benchmark/results/` (`benchmark/results-profile/` with `--profile`). Compute-only results go to `benchmark/results-compute/`. Summary snapshots are archived in `benchmark/archive/` unless `--no-archive` or `--profile` is set.
- The runner measures wall time with recorders enabled by default. Use `--compute-only` for analysis time with recorders disabled on both engines. Run `uv run run_tests.py` for parity comparisons.
- Benchmark results in `summary.json` report `strut_tcl_mode` for direct Tcl cases.

### Native Tcl

`build/strut/strut model.tcl` embeds Tcl 9 and runs each `analyze` command
as the script executes. Set `--output` to choose the results directory. Use
`--input-tcl model.tcl --output results` to evaluate the script in batch and
then solve the assembled analysis stages.
Validation and benchmarks run the same prepared bundle in both engines so they
see the same source order and compatibility updates. Direct Tcl manifests with
`"replay_tcl": "live"` or `"replay_tcl": "domains"` select the corresponding
`--replay-mode` on Strut's live runner. Relative `source` paths resolve from
the sourcing file.

For 3D frames with disjoint rigid diaphragms, a static Lagrange analysis
can precede a Transformation analysis in the same domain. The multiplier
equations participate in LoadControl and DisplacementControl. Switching
to Transformation preserves the committed element state and frozen loads.
This path excludes mixed constraint types and pattern SP constraints.
LoadControl also supports simultaneous Plain patterns with distinct time
series. DisplacementControl requires a single reference pattern.
The reference runner passes
the requested constraint handler directly to OpenSees 3.8.0.

Unsupported commands and forms exit with status 1 and name the command on
stderr. The batch front end reports unsupported model commands even when
the Tcl script catches the error.

`--dump-case-input FILE` writes the field-by-field typed input for batch Tcl
or JSON. Floats use their IEEE 754 bits. `--dump-recorders FILE` writes the
batch Tcl recorder definitions, geometry, and analysis summary used by the
validation harness. The mega-tall builders use `--emit-case-json FILE` to
export the supported 3D benchmark model before shortening it.

OpenSees parity on the validation cases is the native Tcl front end's
correctness check. Front-end unit tests check error reporting for unsupported
or malformed forms. The Mojo builder suite passes `ValueArgs` directly to
`dispatch_builder` and asserts fields across the command families, including
defaults, optional arguments, and documented construction quirks. It also
checks model queries and selected Python behavior through the shared sessions
without Tcl or CPython.

See [the engine API](engine-api.md) for the interfaces shared by the front ends.

## Prescribed material paths

The material path runner reads a single `material` definition and a `strain_history` array. For rate-dependent materials, supply a `strain_rate_history` array of the same length. The optional fixed step `dt` is used by materials that integrate their response in time.


### J2Plasticity

The `J2Plasticity` nD material accepts `K` (bulk modulus), `G` (shear
modulus), `sig0` (initial yield stress), `sigInf` (saturation stress),
`delta` (saturation rate), `H` (linear hardening modulus) and optional
`eta` (viscosity, default zero) in the material's `params` object.
Strut integrates J2 in `stdBrick` and in `SSPquad` with either
`PlaneStress` or `PlaneStrain`. For `eta > 0`, the return mapping uses
`eta / Δt` when the trial domain time exceeds the last accepted time.
Each integration point stores its own committed plastic strain and
hardening variable.

`LayeredShellSection` supports J2 layers directly and through a
`PlateFiber` material. It also accepts `PlateFromPlaneStress` over a
`PlaneStress` wrapper of J2. Both `PlaneStress` and `PlateFiber` accept
`params.material` as the base nD material ID. `PlateFromPlaneStress`
adds its `params.gmod` transverse shear modulus. The standalone
`PlateFiber` section accepts native J2 or a `PlateFiber` material over J2.
Its five thickness points use `params.integration` (`Lobatto` by default,
or `Gauss`/`Legendre`). The section scales transverse shear strain and
resultants by `sqrt(5/6)`. J2 viscosity also applies in shell fibers.

### ElasticOrthotropic

The 3D nD material uses `params.Ex`, `Ey`, `Ez`, `vxy`, `vyz`, `vzx`,
`Gxy`, `Gyz`, `Gzx`, and optional mass density `rho` (default zero).
The Tcl alias `ElasticOrthotropic3D` maps to the same JSON type.
Use `PlateFiber` or `PlateFromPlaneStress` over `PlaneStress` to use
the material in a `LayeredShellSection`. The standalone `PlateFiber` section
also accepts the `PlateFiber` material wrapper.

### NDFiber beam-column sections

`NDFiberSection2d` and `NDFiberSection3d` accept the same geometric `patches`,
`layers`, and `fibers` as their uniaxial counterparts, with nD material IDs.
The Tcl command is `section NDFiber`. A 3D Tcl section includes `-GJ`
(`params.GJ`) or `-torsion` for the builder. The section computes its
torsion response from the fibers. Use `ElasticIsotropic` directly, or
`BeamFiber2d` (2D) and `BeamFiber` (3D) wrappers over `J2Plasticity` or
`ElasticOrthotropic`. These wrappers take `params.material` as the base
material ID.

Force-based beam columns carry the full section flexibility and all
resultants through compatibility. Displacement-based beam columns use
the OpenSees axial and curvature interpolation and a 3D twist gradient.
Their section shear deformations are zero. Section recorders return
`P, Mz, Vy` in 2D and `P, Mz, My, Vy, Vz, T` in 3D, or the matching
generalized deformations.

### WFSection2d

`WFSection2d` takes `params.material`, overall depth `d`, web thickness
`tw`, flange width `bf`, flange thickness `tf`, web-depth subdivisions
`nfdw`, and flange-thickness subdivisions `nftf`. Flange-width subdivisions
`nfbf` and web-thickness subdivisions `nftw` default to one. Tcl accepts
`WFSection2d` and `WSection2d`. The `-nd alpha` option maps to
`params.alpha` and uses the coupled nD beam-column path.

### RCSection2d

`RCSection2d` uses the uniaxial material IDs `params.core`,
`cover_material`, and `steel`. Geometry uses `h`, `b`, and `cover`.
The per-bar reinforcement areas are `Atop`, `Abottom`, and `Aside`.
OpenSees uses at least one subdivision for `nfcore` and `nfcover`
and at least two bars for `nfs`. The section integrates concrete slices
across the depth and places the steel at the face and side bar elevations.

### Elliptical2

`Elliptical2` uses `params.E1`, `E2`, `sigY1`, `sigY2`, `Hiso`,
`Hkin1`, and `Hkin2`. The ordered response codes `code1` and `code2`
default to `Mz` and `Vy`. Each code may be `P`, `Vy`, `Vz`, `T`,
`My`, or `Mz`. Tcl accepts `Elliptical` and `Elliptical2`.
Use the section with `zeroLengthSection` in 2D or 3D. The element applies
its orientation to the section deformation and reports section forces
and deformations in the specified code order.

### Iso2spring

`Iso2spring` accepts `params.tol`, initial shear stiffness `k1`, yield
force `Fy`, post-yield shear stiffness `k2`, vertical stiffness `kv`,
bearing height `hb`, Euler load `Pe`, and optional degradation reference
load `Po` (default zero). Use it in a `zeroLengthSection` with the local
x axis along shear and local y along compression. As in OpenSees, the
section returns two deformations and three resultants, including the
induced moment.

### Plastic-damage concrete

`PlasticDamageConcrete3d` and `PlasticDamageConcretePlaneStress` use
`params.E`, `params.nu`, `params.ft`, and `params.fc`. The optional
parameters `beta`, `Ap`, `An`, and `Bn` default to 0.6, 0.5, 2.0,
and 0.75. Tcl also accepts `PlasticDamageConcrete` as the 3D material name.

Use the 3D definition in bricks or under `PlateFiber` in a shell section.
A `PlateFromPlaneStress` layer can use the native plane-stress definition
or use `PlaneStress` over the 3D definition.

### ASDConcrete3D

Set `params.E` and `params.nu`. Supply `fc` with optional `ft` to
generate both hardening curves, or supply the equivalent strain and
stress arrays `Te`, `Ts`, `Ce`, and `Cs` with optional damage arrays
`Td` and `Cd`. Tcl accepts individual numbers or Tcl lists for curve data.
When `fc` is supplied, OpenSees generates curves and uses `0.1 * fc` if
`ft` is omitted.

Optional parameters include `rho`, `Kc`, `eta`, `cdf`, `tangent`,
`lch_ref` (enables element-length regularization), `nct`, `ncc`, and
`smoothingAngle` in degrees. IMPL-EX is selected with `implex`. Set
`implexAlpha` to change its extrapolation factor and
`implexErrorTolerance` or `implexTimeReductionLimit` to enable error
control. Use the 3D material in bricks or through `PlateFiber` or
`PlaneStress` plus `PlateFromPlaneStress` in shells.

For a continuum material point, `quad_state` accepts an ASDConcrete3D
`response` such as `damage`, `equivalentPlasticStrain`,
`equivalentTotalStrain`, `crackWidth`, `crackPattern`, or `crushPattern`.
Add `average: true` to the strain, damage, or crack-width responses for
the mean over tracked planes. `crackInfo` and `crushInfo` take a
three-component `response_args` direction. The `crackStrain` and
`crushStrain` responses take one reference length. The adjusted curve
responses are `Te`, `Ts`, `Tq`, `Ce`, `Cs`, and `Cq`. Use
`implexError` or `time` for the integration diagnostics.

The `elem_beam_column_joint_recorders_2d` and
`elem_beam_column_joint_recorders_3d` cases compare spring and joint recorder
histories over cyclic loading. The `elem_beam_column_joint_fallback_3d` case
exercises the local line search and substep cutback when the spring response
changes rapidly.

The Joint2D recorder cases cover the Transformation handler’s static
displacement reset, both time-varying arm modes with a connected truss, and
cyclic NormalizedPeak, ParkAng, Mehanny, and HystereticEnergy histories.

`uv run python scripts/check_element_responses.py` compares the named element
responses with the pinned OpenSeesPy wheel. Build the local extension with
`uv run python scripts/build_mojo_solver.py --python`. The Tcl-only
`ZeroLengthVG_HG` probe also needs the pinned OpenSees Tcl executable and the
Strut CLI from `uv run python scripts/build_mojo_solver.py`. Use
`--reference-tcl` and `--candidate-tcl` to override those executable paths.
Each name runs in a fresh process so an upstream crash appears in the report
and the remaining probes run. Use `--sample` for the shorter response-name
list, or `--reference-python` to select a separate interpreter containing the
pinned OpenSeesPy wheel.

Use `--element` to select a probe model (repeatable) and `--element-level` to
omit section queries. The planar and spatial `elasticBeamColumn`,
`forceBeamColumn`, and `dispBeamColumn` models are included; the spatial model
names end in `3d`.

Use `--beam-sections all` to report the planar beam-column section inventory
by element type. Use `--beam-sections fibers` to limit it to the
coordinate-based fiber material queries.

Pass `--dimension 3` with either filter to use the spatial force-based and
displacement-based beam-column probe models. The expanded section inventory
also checks the section selector and direct fiber indices. The spatial and
planar fiber response fixtures exercise five uniaxial materials beyond the
elastic range of the steels.

Use `--yielded` to isolate the fiber material calls on both beam-column types
after three displacement-controlled steps to 0.0033 compressive strain.
This probes the closest fiber and each of the five material tags separately.

Use `--element truss --element zeroLength` to select these two probes. The
truss is loaded past yield. The zero-length probe uses two materials, a rotated
basis, and a transient analysis with Rayleigh damping. The
`truss_zero_length_responses` fixture compares the queries and recorder
histories for Steel01, Steel02, ElasticPP, Elastic, and Concrete01.

The `corotTruss2d` and `corotTruss3d` probes load a diagonal truss past
yield and check both material selector spellings. The
`corot_truss_responses` fixture also checks recorder output for the accepted
force and deformation names and time output for rejected names.

The `trussSection2d`, `trussSection3d`, `corotTrussSection2d`, and
`corotTrussSection3d` probes use a yielding uniaxial section. They exercise the unnumbered and numbered section requests and a
selector beyond the single available section. The `truss_section_responses`
fixture adds elastic sections and checks recorder matrices and time columns.

The `zeroLengthSection2d` and `zeroLengthSection3d` probes exercise a yielded
axial section. The `zero_length_section_responses` fixture loads both axial
and moment channels and checks the original section component order in
queries and recorder files.

The `twoNodeLink2d` and `twoNodeLink3d` probes use a diagonal link with
two material directions and transient Rayleigh damping. The
`two_node_link_responses` fixture checks local and basic responses, both
materials, and the time column for rejected response names.

The `CoupledZeroLength2d` and `CoupledZeroLength3d` probes load both coupled
directions past yield. The `coupled_zero_length_responses` fixture covers
the unnumbered material response syntax and rejects a numbered selector.

The `zeroLengthND2d` and `zeroLengthND3d` probes compare the nD material and
basic responses directly. The 3D global-force queries expose the pinned
engine's out-of-bounds orientation reads. The check reports the four
excluded entries for each alias and compares all reproducible values.
The recorder fixture compares the reproducible responses.

The `Truss2-2d`, `Truss2-3d`, `CorotTruss2-2d`, and `CorotTruss2-3d` probes
exercise the four-node truss factories with yielded material states. The
`truss_auxiliary_responses` fixture checks their different local-force
spellings, both material selector spellings, and recorder time columns.

The `InertiaTruss2d` and `InertiaTruss3d` probes generate relative acceleration
in a Newmark analysis. The `inertia_truss_responses` fixture compares the
acceleration and axial force aliases and rejected global-force names.
