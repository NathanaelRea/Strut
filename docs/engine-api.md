# Strut front ends and engine API

The batch entry point in `src/mojo/engine_api` accepts a typed `CaseInput`, source paths, and run options through `submit_case`. The solver receives that value in memory. The engine and engine API have no dependency on Tcl. The JSON CLI parses its file, standard input, or binary cache into the same `CaseInput`. Binary case caches remain disk formats.

The Tcl front end in `src/mojo/frontends/tcl` embeds Tcl 9 and translates Tcl object arguments into model operations. The front-end-independent `CaseBuilder` builds supported static cases directly into `CaseInput`, including loads, analysis stages, and recorders. The builder also resolves ordering and defaults that the Python Tcl converter produces for that subset. A future OpenSeesPy-style extension can hold a `CaseBuilder` per model, translate Python arguments into its typed methods, and submit the finished input through the same API.

The existing interactive solver still owns its state inside the session loop. The CLI exposes that loop through `run_session_stdio` and the existing line protocol. A future typed session API needs to own the analysis continuation and expose typed stage, step, response, and reset methods. The line protocol can then translate messages into those methods. The existing loop still decodes JSON session commands internally, including staged recorder replacements.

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
The harness routes manifests marked interactive or replay to the Python driver.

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

The enabled direct-Tcl corpus contains 268 native batch cases and 107 interactive
or replay cases. All native cases match the converter's typed input byte for byte
under `uv run scripts/report_native_tcl.py --check --all-blockers`. End-to-end
measurements are in the [performance log](performance-log.md#model-build-and-start-up).
