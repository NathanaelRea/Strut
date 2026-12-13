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

The GUI's Python and Tcl adapters read complete rows as they are appended. A
`progress` event (at most four per second) can carry a `monitor` delta with the
committed steps and motion samples observed since the previous update for the
same `call`.
`monitor.steps[*].step` is the original one-based ordinal within that native
call, so it continues across progress events and resets at the next
`analyze-start`. The final `analyze` event carries the authoritative monitor
snapshot, including all traced steps for the call and public convergence
queries for its final state. The final event's return code can indicate
failure even when the trace contains successful commits.

`monitor.motions` contains one `{axis, times, values}` series per sampled
excitation direction, with zero-based axes and summed acceleration for
patterns on the same axis. For clients that use a single series,
`monitor.motion` selects the lowest traced axis, or the lowest queried axis
when trace samples are unavailable. The final snapshot includes start and
end samples from the public load-factor queries when available.
`monitor.patternMotions` optionally carries `{tag, axis, times, values}`
series for identifiable pattern samples. The trace has directions but no
pattern tags. Traced samples can be attributed to a pattern when the probe
knows one pattern on that axis and the row contains one entry for it. For
shared axes, per-pattern series can include individually queried endpoints,
and the committed history remains available as an axis total.
