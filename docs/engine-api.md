# Strut front ends and engine API

The batch entry point in `src/mojo/engine_api` accepts a typed `CaseInput`, source paths, and run options through `submit_case`. The solver receives that value in memory. The engine and engine API have no dependency on Tcl. The JSON CLI parses its file, standard input, or binary cache into the same `CaseInput`. Binary case caches remain disk formats.

The Tcl front end in `src/mojo/frontends/tcl` embeds Tcl 9 and translates Tcl object arguments into model operations. The front-end-independent `CaseBuilder` builds the currently supported static truss subset directly into `CaseInput`, including loads, analysis stages, and recorders. The builder also resolves ordering and defaults that the Python Tcl converter produces for that subset. A future OpenSeesPy-style extension can hold a `CaseBuilder` per model, translate Python arguments into its typed methods, and submit the finished input through the same API.

The existing interactive solver still owns its state inside the session loop. The CLI exposes that loop through `run_session_stdio` and the existing line protocol. A future typed session API needs to own the analysis continuation and expose typed stage, step, response, and reset methods. The line protocol can then translate messages into those methods. The existing loop still decodes JSON session commands internally, including staged recorder replacements.

Build with a uv-managed Python distribution that bundles Tcl 9. The build finds the shared library and its init scripts in the managed installation. At runtime, `TCL_LIBRARY` can point to a different Tcl 9 script library. Pass `--without-tcl` to `scripts/build_mojo_solver.py` to build the JSON-only binary `build/strut/strut_json`.
