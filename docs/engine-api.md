# Strut front ends and engine API

The Tcl-free API in `src/mojo/engine_api/` accepts a typed `CaseInput`, source
paths, and run options through `submit_case`. The engine receives the input in
memory. The JSON CLI parses a file, standard input, or a binary cache into
the same type.

The front end in `src/mojo/frontends/tcl/` embeds Tcl 9 and translates
Tcl objects into model operations on `CaseBuilder`. The builder is shared
engine API code. It resolves ordering and defaults and builds loads,
analysis stages, and recorders directly into `CaseInput`.

For interactive runs, `CaseSession` sends typed commands to a solver worker.
The worker keeps its analysis continuation on its own stack. A compatible
repeat continues in the same static or transient driver with its workspaces,
matrix structure, and factors available. The caller waits for a committed
result and keeps the Tcl interpreter on its original thread. Closing the
domain joins the worker. The engine also exposes a stdio adapter for typed
session commands, including compact repeats.

Use `--interactive-tcl` for Tcl scripts that inspect committed results between
analyses. The harness selects this mode for manifests marked `interactive_tcl`
or `replay_tcl`. Live replay publishes recorder rows to open Tcl channels and
captures statuses, queries, and domain snapshots. Domains replay publishes
the domain recorder layout and omits analyze-status rows. The session opens
the domain on demand, keeps intermediate files in a temporary directory, and
runs compatible steps in place. Run `wipe` before rebuilding the topology
after an analysis. For example, `remove element 2` after an `analyze` call
reports that the operation requires a new domain.

Use a uv-managed Python distribution that bundles Tcl 9 to build the binary.
The build finds the Tcl shared library and its initialization scripts in that
installation. At runtime `TCL_LIBRARY` can select another Tcl 9 script library.
Pass `--without-tcl` to `scripts/build_mojo_solver.py` to build the JSON-only
binary at `build/strut/strut_json`.

## Port a Tcl command family

1. Read the pinned OpenSees implementation and check that OpenSees 3.8.0 accepts the command.
2. Put typed operations under `src/mojo/engine_api/builder/`. Take a `mut CaseBuilder` and typed values. Keep Tcl objects and argument parsing in `src/mojo/frontends/tcl/commands/`.
3. Reuse `frontends/tcl/arguments.mojo` to parse arguments before changing the builder. Use `expect` for malformed calls and `require` for unsupported forms.
4. Register the commands with their family in `frontends/tcl/__init__.mojo`.
5. For a typed schema change, run `uv run scripts/generate_case_input_dump.py` and format the generated Mojo.
6. Build with bounds checks. Run `uv run scripts/check_native_tcl.py` and `uv run run_tests.py`. Update the digests deliberately after verifying any intended typed input changes.

The batch builder tracks the active model declaration and the fixities,
coordinates, and DOF counts of retained nodes. The final model DOF count is
the maximum of the last declaration and the retained node DOF counts.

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

The batch Tcl front end builds typed models with mixed node DOF counts and
lowers 1D trusses into the planar solver. Static and transient stages snapshot
analysis settings at each `analyze` call. The builder merges equivalent stages
and captures recognized Tcl retry branches as typed solver attempts.
Displacement-controlled loops can supply an explicit displacement limit.

Batch eigen queries can replay committed stages through the engine and
return eigenvalues to Tcl. `modalDamping` passes the selected ratios and mode
count to the next transient stage. Recorders can select a region and take
effect at the current stage. The builder also stages material and permeability
updates, initial-state resets, and load changes.

Relative input paths resolve from the sourcing file and support case-insensitive
lookup and PEER motion aliases. The typed beam input stores the transform
type and orientation. The batch front end supports translational bar ties
and 2D or 3D beam ties through `rigidLink` with Transformation constraints.
A 3D beam stores three translational constraint rows and ties its rotations
with `equalDOF`.

Batch Tcl excludes `eleResponse` from `info commands`. Some staged scripts
use that lookup to choose recorder-based output. Interactive Tcl registers
its live element queries independently.

### Regression guards

OpenSees recorder and query comparisons in `tests/validation/test_parity_cases.py`
are the primary oracle. The native Tcl corpus check covers 624 enabled cases.
It checks the SHA-256 of each of the 515 batch typed inputs and runs the 109
interactive and replay cases. Interactive output is covered by OpenSees
parity. Focused unit tests check small typed input and recorder snapshots.

Four planar frame eigen cases use the engine's assembled beam mass to obtain
the finite spectrum, including cases with massless rotations. Their
`__strut_query_eigen.out` values differ in the last digits from the historical
mass-condensation implementation. The rigid diaphragm consequence example
queries the current committed beam force and shows a thirteenth-digit
difference in `rigid_diaphragm_summary.out` from the historical force replay.
All five pass the OpenSees comparison.

Measurements are recorded under [start-up](performance-log.md#model-build-and-start-up)
and [interactive Tcl](performance-log.md#interactive-tcl-scripts-analyze-in-a-loop-queries-between-analyses).
