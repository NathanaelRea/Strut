"""Session polling, timing, reporting and Tcl batching."""

comptime SESSION_POLL_DELAY_NS = 25_000

# Count smaller solves without timing them to avoid two clock reads.
comptime LINEAR_TIMING_MIN_EQUATIONS: Int = 16

# Tcl retry loops. Cache sizes are embedded directly in the parser script.
comptime TCL_RETRY_MAX_STEPS = 500
comptime TCL_RETRY_STEP_MARGIN = 2
comptime TCL_RETRY_BODY_CACHE_LIMIT = "4096"
comptime TCL_RETRY_BRANCH_CACHE_LIMIT = "256"

# Step and stage progress is advisory, and one write costs more than a whole step of a
# small model, so it is rate limited by wall time. Model size needs no special case:
# steps slower than the interval still report every step.
comptime RUN_PROGRESS_MIN_INTERVAL_NS: Int = 100_000_000
