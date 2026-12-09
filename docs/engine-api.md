# Strut front ends and engine API

The Tcl-free API in `src/mojo/engine_api/` accepts a typed `CaseInput`, source
paths, and run options through `submit_case`. The engine receives the input in
memory. The JSON CLI parses a file, standard input, or a binary cache into
the same type.

The OpenSees command layer in `src/mojo/frontends/opensees/` reads arguments
through `CommandArgs`, calls typed operations on `CaseBuilder`, and returns
typed `Reply` values. The builder resolves ordering and defaults and builds
loads, analysis stages, and recorders directly into `CaseInput`.
`src/mojo/frontends/tcl/` embeds Tcl 9, adapts Tcl objects on demand, and
renders replies for Tcl scripts. The Python front end in
`src/mojo/frontends/python/` uses `ValueArgs` for owned CPython values and
publishes OpenSeesPy recorder files. `src/mojo/python_module.mojo` binds
`strut.opensees` to one process-wide session. Build it with
`uv run python scripts/build_mojo_solver.py --python`.

For interactive runs, `OpenSeesSession` owns the builder, the active pattern
and Fiber section, and the `CaseSession` that sends typed commands to a solver
worker.
The worker keeps its analysis continuation on its own stack. A compatible
repeat continues in the same static or transient driver with its workspaces,
matrix structure, and factors available. The caller waits for a committed
result. The Tcl caller keeps its interpreter on the original thread. Closing the
domain joins the worker. The engine also exposes a stdio adapter for typed
session commands, including compact repeats.

Positional Tcl scripts and `--interactive-tcl` can inspect committed results
between analyses. The harness selects the live runner for manifests marked `interactive_tcl`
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
Every CLI build includes Tcl. Run `strut model.json` for a JSON case or
`strut model.bin` for a binary input cache. Both write to `model/` next to the
input by default. Use `--output <dir>` to choose another directory.

## Port an OpenSees command family

1. Read the pinned OpenSees implementation and check that OpenSees 3.8.0 accepts the command.
2. Put typed operations under `src/mojo/engine_api/builder/`. Take a `mut CaseBuilder` and typed values.
3. Parse command arguments in `src/mojo/frontends/opensees/commands/` using `CommandArgs` and the helpers in `args.mojo`. Use `expect` for malformed calls and `require` for unsupported forms. Return typed `Reply` values for queries and statuses.
4. Route the command in `frontends/opensees/dispatch.mojo` or `frontends/opensees/session.mojo`. Register its Tcl name in `frontends/tcl/__init__.mojo` or `frontends/tcl/session.mojo` as appropriate. Keep Tcl evaluation, result formatting, and recorder publication in the Tcl adapter.
5. For a typed schema change, run `uv run scripts/generate_case_input_dump.py` and format the generated Mojo.
6. Build with bounds checks and run `uv run run_tests.py`. OpenSees parity on the validation cases is the correctness check. Add a parity case for a new command family.

The batch builder tracks the active model declaration and the fixities,
coordinates, and DOF counts of retained nodes. The final model DOF count is
the maximum of the last declaration and the retained node DOF counts.

### File ownership for parallel work

Builder paths are relative to `src/mojo/engine_api/builder/`. Command
parsers are under `src/mojo/frontends/opensees/commands/`. Tcl-specific
glue lives under `src/mojo/frontends/tcl/`.

| Track | Typed builder files | OpenSees command parsers | Tcl glue |
| --- | --- | --- | --- |
| Materials and sections | `materials.mojo`, `materials_state.mojo`, `sections.mojo` | `materials.mojo`, `nd_materials.mojo`, `sections.mojo` | `fiber_body.mojo` evaluates Fiber bodies |
| Elements | `elements.mojo`, `elements_state.mojo` | `elements.mojo` and element family files | Batch and interactive registration |
| Loads and analyses | `loads.mojo`, `patterns.mojo`, `patterns_state.mojo`, `analysis.mojo`, `analysis_state.mojo` | `loads.mojo`, `patterns.mojo`, `time_series.mojo`, `analysis.mojo` | Pattern proc, `host.mojo` resolves paths, and `batch_analysis.mojo` captures scripted loops |
| Topology and recorders | `model.mojo`, `nodes.mojo`, `constraints.mojo`, `mass.mojo`, `transforms.mojo`, `recorders.mojo` | Matching family files | Recorder metadata and publication |
| Interactive | `engine_api/session.mojo` runs typed solver commands | `frontends/opensees/session.mojo` owns command state, analysis continuation, and queries | `frontends/tcl/session.mojo` runs scripts, sandboxes I/O, and captures replay rows |

A change to the engine input schema also regenerates `engine_api/debug.mojo`.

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
are the primary oracle. For frontend refactors, compare the SHA-256 of the
typed inputs dumped by the base and changed binaries for enabled batch Tcl
cases. Run the enabled interactive and replay cases through OpenSees parity.
Focused unit tests cover Tcl diagnostics and typed input generation.

Four planar frame eigen cases use the engine's assembled beam mass to obtain
the finite spectrum, including cases with massless rotations. Their
`__strut_query_eigen.out` values differ in the last digits from the historical
mass-condensation implementation. The rigid diaphragm consequence example
queries the current committed beam force and shows a thirteenth-digit
difference in `rigid_diaphragm_summary.out` from the historical force replay.
All five pass the OpenSees comparison.

Measurements are recorded under [start-up](performance-log.md#model-build-and-start-up)
and [interactive Tcl](performance-log.md#interactive-tcl-scripts-analyze-in-a-loop-queries-between-analyses).
