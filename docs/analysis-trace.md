# Committed analysis step trace

Set `STRUT_ANALYSIS_TRACE` to a writable file path to collect committed steps
from Strut's live Tcl CLI or Python engine. For example:

```sh
STRUT_ANALYSIS_TRACE="$PWD/steps.tsv" strut --interactive-tcl model.tcl
```

Use a fresh file for each run. Strut appends one line per committed step and
closes the file after each write. An unset or empty variable disables the
trace. A destination that cannot be written disables tracing for that solver
session. Analysis commands keep their normal return values and solve behavior.

Each row has five tab-separated fields:

| Field | Contents |
| --- | --- |
| Step | One-based ordinal within the native analyze call |
| Time | Committed domain time, or load factor for a static path integrator |
| Iterations | Convergence test iteration count, or zero if no test iterations were recorded |
| Norms | Comma-separated convergence test norms, including the test's usual padding |
| Excitation | Comma-separated `direction:acceleration` pairs, with a one-based direction and scaled ground acceleration for each active UniformExcitation |

Empty norm and excitation fields retain their tab delimiters. If a call fails
after committing some steps, the file includes those steps. Failed trials and
rolled-back retries do not produce rows. An analyze call with no commits produces
no rows.

The GUI reads these rows when each native analyze call finishes. It retains the
public convergence queries for the call's final state, including failure
details, and uses the trace for committed-step history. For the motion chart it
sums the excitation values on the lowest active axis and includes the
call's starting acceleration when available.
