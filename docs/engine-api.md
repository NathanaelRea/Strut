# Strut front ends and engine API

The batch entry point in `src/mojo/engine_api` accepts a typed `CaseInput`, source paths, and run options through `submit_case`. The solver receives that value in memory. The engine and engine API have no dependency on Tcl. The JSON CLI parses its file, standard input, or binary cache into the same `CaseInput`. Binary case caches remain disk formats.

The Tcl front end in `src/mojo/frontends/tcl` embeds Tcl 9 and translates Tcl object arguments into model operations. The front-end-independent `CaseBuilder` builds supported static cases directly into `CaseInput`, including loads, analysis stages, and recorders. The builder also resolves ordering and defaults that the Python Tcl converter produces for that subset. A future OpenSeesPy-style extension can hold a `CaseBuilder` per model, translate Python arguments into its typed methods, and submit the finished input through the same API.

The staged dispatcher consumes typed session commands. The stdio adapter translates the existing Python runner's requests, including compact repeats, and preserves its line and binary replies. For in-process callers, `CaseSession` starts a solver worker and exchanges typed commands and responses with it. The worker keeps the analysis continuation on its own stack. A compatible repeat can continue inside the same static or transient driver with its workspaces, matrix structure, and factors still available. The caller waits synchronously for a committed result and can use Tcl or another interpreter on its original thread. Closing the domain joins the worker before its state is released.

The CLI selects the native session driver for `--interactive-tcl`. The Python launchers select that route for manifests marked `interactive_tcl` or `replay_tcl`. A native unsupported form exits 78 and the launchers rerun the script through the Python interactive runner. Set `STRUT_TCL_FRONTEND=python` to select Python directly. Ordinary `--input-tcl` continues through the batch builder and supports `--dump-case-input`.

The native driver keeps one Tcl interpreter across analyses and wipes. It keeps intermediate solver and Tcl-generated input files in a private temporary directory and publishes recorder and query outputs in the requested result directory. It opens the typed solver domain on demand, runs compatible static and transient steps in place, and restarts the analysis driver when Tcl changes controls. Its live mode publishes committed recorder rows to open Tcl channels and captures statuses, query values, and domain snapshots. Domains mode writes the same recorder layout and omits analyze-status rows, as the Python domains runner does. The coverage report checks batch typed dumps and interactive recorder and query files against their Python oracles.

Live Tcl topology removal after an analysis routes to Python. For example, adding `remove element 2` immediately after the first `analyze 1` in [the topology removal test](../tests/unit/test_native_tcl_session.py) makes Python raise `changing this model after analyze requires a new domain`. Native Tcl returns exit 78 for that form.

Build with a uv-managed Python distribution that bundles Tcl 9. The build finds the shared library and its init scripts in the managed installation. At runtime, `TCL_LIBRARY` can point to a different Tcl 9 script library. Pass `--without-tcl` to `scripts/build_mojo_solver.py` to build the JSON-only binary `build/strut/strut_json`.

## Port a Tcl command family

1. Read the pinned OpenSees implementation and the Python Tcl converter, including the converter's output ordering and defaults.
2. Put typed operations under `src/mojo/engine_api/builder/`. Take a `mut CaseBuilder` and typed values. Keep Tcl objects and parsing in `src/mojo/frontends/tcl/commands/`.
3. Reuse `frontends/tcl/arguments.mojo` to parse arguments before changing the builder. Use `expect` for malformed calls and `require` with the unsupported form for valid calls outside the native subset.
4. Add the commands to the family's registration in `frontends/tcl/__init__.mojo`. A new family also needs an import. Commands known to the Python converter default to requesting fallback until a family registers them.
5. If the typed input changes, run `uv run scripts/generate_case_input_dump.py` and format the generated Mojo. The source-scan unit test checks the generated field traversal.
6. Build with bounds checks, compare typed inputs with `uv run scripts/report_native_tcl.py --check`, and run the solver tests.

The batch builder tracks the active model declaration and the fixities, coordinates
and DOF counts of previously declared nodes. The final model DOF count is the
maximum of the last declaration and all retained nodes, matching the converter.

### File ownership for parallel work

The builder paths below are under `src/mojo/engine_api/builder/`. Tcl command
paths are under `src/mojo/frontends/tcl/commands/`.

| Track | Builder files | Tcl files |
| --- | --- | --- |
| Materials and sections | `materials.mojo`, `materials_state.mojo`, `sections.mojo` | `materials.mojo`, new `sections.mojo` |
| Elements | `elements.mojo`, `elements_state.mojo` | `elements.mojo` |
| Loads and analyses | `loads.mojo`, `patterns.mojo`, `patterns_state.mojo`, `analysis.mojo`, `analysis_state.mojo` | `loads.mojo`, `patterns.mojo`, `analysis.mojo` |
| Topology and recorders | `model.mojo`, `nodes.mojo`, `constraints.mojo`, `mass.mojo`, `transforms.mojo`, `recorders.mojo` | Matching family files |
| Interactive | New typed session entry point under `src/mojo/engine_api/` | New session driver under `src/mojo/frontends/tcl/` |

Coordinate additions to `src/mojo/frontends/tcl/__init__.mojo` when registering
new command names. Each existing family has its own registration. The family
state modules can grow independently. A change to the engine input schema also
regenerates `engine_api/debug.mojo`.

### Current batch scope

The batch Tcl frontend builds typed models with mixed node DOF counts and lowers
1D trusses into the planar solver. Static and transient stages snapshot the
analysis settings at each `analyze` call. Reconfiguration and `wipeAnalysis`
can occur between calls. Adjacent equivalent stages merge using the converter's
time, load, and recorder rules. Recognized Tcl failure branches become typed
solver attempts, and displacement-controlled loops can supply an explicit
displacement limit.

Batch eigen queries can replay committed stages through the engine and return
typed eigenvalues to Tcl. The planar batch eigen path follows the converter's
initial-stiffness and mass condensation rules. `modalDamping` passes the requested
ratios and mode count into the next transient stage. Recorder declarations can
select a region and take effect at the current stage. The builder also stages
material updates, permeability changes, initial-state resets, and load changes.

The frontend supports the converter's restricted file operations for staged
inputs, including case-insensitive path resolution and PEER motion aliases.

The current typed element schema carries transform
type and orientation. The Python converter accepts a positional orientation
in 3D and drops properties after that vector, including joint offsets. Its
2D positional parser rejects an offset flag in the orientation position.
Native `rigidLink` supports translational bar ties and 2D or 3D beam ties
with Transformation constraints. A 3D beam stores three translational
constraint rows and an equalDOF tie for the rotations. The Python converter
has no handler for `rigidLink`. The planar unit test compares the typed
output against equivalent commands that converter supports.

Both CLI paths check the typed input before dumping or running it. The JSON
path also checks the source document before parsing to preserve the diagnostics
for malformed input and options whose original spelling or presence is lost
during parsing.

All 624 enabled direct-Tcl manifests run natively under
`uv run scripts/report_native_tcl.py --check --all-blockers`. The report
compares batch typed inputs with the Python converter and interactive or replay
outputs with the Python runner. Four planar eigen frame cases differ in
`__strut_query_eigen.out` because the native engine assembles the beam mass
while the Python runner condenses the mass nullspace. The rigid diaphragm
example differs in `rigid_diaphragm_summary.out` due to force replay roundoff.
All five cases pass OpenSees parity.

Batch Tcl keeps `eleResponse` out of `info commands`, matching the converter.
The staged portal-frame script guards its live report with that lookup and
uses recorders for parity. Direct calls request fallback. Interactive Tcl
registers its live element queries independently.

Interactive Tcl uses the batch builder's initial planar nodal-mass condensation,
and obtains mode shapes lazily from the typed session. The driver reuses an
open constraint mapping for Plain and Transformation when the domain has
no multi-point constraints or support motion. The same engine modal
solve can fill session mode shapes and return the eigenvalues to a batch caller.
Initial planar generalized eigenanalysis with beam mass uses the engine's
assembled stiffness and mass. OpenSees ARPACK applies the shift-invert
operator by multiplying by the assembled mass and solving with the shifted
stiffness. Strut factors the unshifted stiffness and solves the symmetric
reciprocal eigenproblem. Both approaches retain the finite spectrum when
lumped mass leaves rotations massless. The Python converter obtains those
same finite modes by projecting onto the mass range and statically
condensing the massless DOFs.

For a cantilever from (0, 0) to (3, 4) with area 2, Young's modulus 200,
moment of inertia 3 and consistent mass density 4, pinned OpenSees returns
approximately 2.995246116900906, 12.000000000000005 and 290.7647538830987
with `eigen -fullGenLapack 3`. The default ARPACK solver returns the first
two modes with `eigen 2`. It requires fewer requested modes than free DOFs.

The rigid-diaphragm example queries planar beam basic deformation and
global force from the committed interactive session. In the first
unconstrained steel force-beam iteration, the session reports axial force
`-0.0887560950574878` and the deferred Python runner reports
`-0.0887560950574428`. The native query reads the force state from the
current solver run. The Python query rebuilds a staged input, reruns the
load history and reads the last recorder row. Both format the result to
15 significant digits. The different analysis execution paths introduce
roundoff in the committed force. The two paths report the same axial
deformation for that iteration.

Pinned OpenSees 3.8.0 reports `-0.08875609505749036676` for that force.
All eight native force and deformation pairs pass the case's OpenSees
parity tolerances. The Python report's byte comparison can still detect
the roundoff difference in `rigid_diaphragm_summary.out`.
Measurements are in the performance log, under
[start-up](performance-log.md#model-build-and-start-up) and
[interactive scripts](performance-log.md#interactive-tcl-scripts-analyze-in-a-loop-queries-between-analyses).
