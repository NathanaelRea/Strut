# Possible OpenSeesPy bugs

`strut.opensees` matches the pinned OpenSeesPy 3.8.0.0 wheel, including behavior that looks wrong. This file records behavior that only the Python interpreter or wheel shows. Bugs that also affect OpenSees Tcl belong in [opensees-bugs.md](opensees-bugs.md). Line numbers refer to the source in `docs/agent-reference/OpenSees/SRC/`.

Each entry gives the source location, the effect, what Strut does, and where it shows up in tests. The [OpenSeesPy harness](harness.md#openseespy-drop-in-parity) describes how the cases run.

## The Drift recorder misparses its node and direction flags

- **Source:** `recorder/DriftRecorder.cpp:102–152`. The factory tests the node flags with `strcmp(...) < 0` and the DOF and perpendicular-direction flags with nonzero comparisons. The `-jNode` branch indexes its list using the size of the i-node list. The Tcl parser in `recorder/TclRecorderCommands.cpp:1580–1632` recognizes the flags by equality.
- **Effect:** The wheel rejects valid Tcl-form recorder arguments with `WARNING: failed to get dof`. A model with vertical separation along z can fail to initialize the recorder, which leaves no drift file, even when both nodes and the requested DOF are valid.
- **Strut:** The native Tcl and Python Drift commands keep their own recorder implementation. The JSON-to-Python generator records both nodal displacements at 17 significant digits and applies the formula from `DriftRecorder::record` after flushing recorders.
- **Tests:** The OpenSeesPy ports of Examples 5–8 omit the Drift file. The generated megatall smoke case and both 40-step variants exercise drift in the third coordinate direction. See also the [benchmark notes](../benchmark/README.md).

## wipe retains the last model dimensions

- **Source:** `interpreter/OpenSeesCommands.cpp:970–1010` clears the domain and analysis but leaves `ndm` and `ndf` on `OpenSeesCommands`. The dimension queries use those fields at `interpreter/OpenSeesOutputCommands.cpp:2008–2082`. `domain/node/Node.cpp:66–80` uses the same fields when creating a node.
- **Effect:** A fresh process reports `[0]` for both dimensions and rejects `node()` before `model()`. After `wipe()`, the dimensions from the last model are still visible, and `node()` can use them to create a node in the newly empty domain. Domain time resets to zero.
- **Strut:** The Python front end restores the previous dimensions after clearing the domain.
- **Tests:** `query_helpers` captures creation after a wipe. `malformed_calls` captures the fresh-process error.
- **Builder test** `test_python_wipe_keeps_model_dimensions`.

## Whitespace trimming can return a dangling pointer

- **Source:** `interpreter/PythonModule.cpp:108–128` takes the UTF-8 pointer from a temporary Unicode substring and decrements its reference count before returning the pointer.
- **Effect:** A command with surrounding whitespace can read freed storage while matching the trimmed name or option.
- **Strut:** The Python front end copies strings into owned values and trims the copies when the command reads them.
- **Tests:** The Python argument-conversion test accepts a whitespace-padded `Path` time-series type. The parity corpus uses unpadded type names.
- **Builder test** `test_typed_argument_words_trim_owned_strings` checks trimming of owned strings.

## The integer reader admits floats at its type check

- **Source:** `interpreter/PythonModule.cpp:137–155` calls `PyLong_AsLong` on objects that pass a type check for integers, floats, or booleans, then stores the result in a C `int`.
- **Effect:** A Python float fails the conversion even when it represents an integer. A Python integer that fits in C `long` is narrowed to C `int` without a separate range check.
- **Strut:** `ValueArgs.integer` rejects floats and narrows boxed integers through `Int32` on the supported target.
- **Tests:** The Tcl-free argument smoke check exercises float rejection and integer narrowing.
- **Builder test** `test_typed_argument_integer_conversion`.

## eleForce accepts a component one past the end of the force vector

- **Source:** `interpreter/OpenSeesOutputCommands.cpp:1170–1183` compares the zero-based component to the vector size using a strict inequality.
- **Effect:** Asking for the one-based component `size + 1` can read past the vector.
- **Strut:** The session rejects components greater than the vector size.
- **Tests:** The Python query unit test checks the rejection. The `elastic_truss` parity case queries the full vector.

## The elastic 2D beam `deformations` recorder writes time alone

- **Source:** `element/elasticBeamColumn/ElasticBeam2d.cpp:1504–1531`, in `ElasticBeam2d::setResponse`, checks `deformatons` (missing the second "i") beside the valid `basicDeformations` and `basicDeformation` aliases.
- **Effect:** The published elastic portal and cantilever earthquake examples request `deformations`. With `-time`, the recorder writes time alone.
- **Strut:** The Python front end suppresses those elastic 2D beam response columns and keeps the time column.
- **Tests:** `doc_example1b` and `doc_example2a` capture the time-only files.
- **Builder test** `test_python_elastic_beam_deformations_recorder_keeps_time_only`.

## KrylovNewton silently ignores a standalone `-initial`

- **Source:** `interpreter/OpenSeesCommands.cpp:2563–2605`, in `OPS_KrylovNewton`, consumes unknown option tokens without a diagnostic.
- **Effect:** `algorithm('KrylovNewton', '-initial')` keeps the default current tangents. The recognized options are `-iterate initial` and `-increment initial`.
- **Strut:** The Python front end ignores the standalone `-initial` token and keeps the other arguments.
- **Tests:** `doc_example3b` exercises the standalone flag on its pushover retry.
- **Builder test** `test_python_krylov_newton_ignores_bare_initial_flag`.

## NewtonLineSearch dereferences a null option for a bare number

- **Source:** The pinned Tcl parser in `tcl/commands.cpp:4154–4224` skips an unrecognized word, including a positional tolerance, and keeps the default line-search tolerance of 0.8. The wheel's `OPS_NewtonLineSearch` in `interpreter/OpenSeesCommands.cpp:2864–2935` calls `strcmp` on the result of `OPS_GetString` without checking for null. The Python argument reader in `interpreter/PythonModule.cpp:233–252` returns null for a numeric object.
- **Effect:** A bare numeric tolerance passes a null pointer to `strcmp` in the wheel, while Tcl ignores the word.
- **Strut:** The JSON-to-Python generator omits the bare number to keep the Tcl parser's effective tolerance. The Tcl generator keeps the original argument.
- **Tests:** The 40-step megatall transient chain contains positional tolerances of 0.75 and 0.8.

## A transient integrator set during static analysis is dropped

- **Source:** `interpreter/OpenSeesCommands.cpp:511–519` deletes a transient integrator requested while a static analysis is active. `setHandler` at lines 430–439 also refuses to replace the handler while an analysis exists.
- **Effect:** A later `analysis('Transient')` can supply Newmark's default 0.5 and 0.25, losing the configured coefficients.
- **Strut:** Generated Python scripts call `wipeAnalysis` between stages that set up independent analyses. Domain state and frozen loads persist. Stages marked to resume the integrator keep it.
- **Tests:** The megatall smoke case exposes the warning. Both 40-step variants request Newmark 0.55 and 0.2765625 after gravity.
