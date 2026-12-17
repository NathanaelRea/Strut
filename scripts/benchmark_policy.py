"""Measurement defaults and reporting thresholds for the benchmark entry points."""

# The CI comparison alternates two builds and confirms timing regressions.
CI_REPEAT = 5
CI_WARMUP = 1
CI_CONFIRM_REPEAT_MULTIPLIER = 2
CI_CONFIRM_WARMUP = 1
CI_MAX_REGRESSION_PCT = 15.0
CI_TIME_MIN_MS = 20.0
CI_MIN_EFFECT_PCT = 3.0
CI_BOOTSTRAP_RESAMPLES = 10_000
CI_BOOTSTRAP_QUANTILES = 40  # First and last boundaries give the 95% interval.

# The local A/B comparison reports a minimum and can filter fast cases.
AB_REPEAT = 1
AB_MIN_MS = 0.0
AB_MIN_EFFECT_PCT = 5.0

# Both two-build comparisons use the same output comparison defaults.
SOLVER_TIMEOUT_SECONDS = 600.0
SOLVER_OUTPUT_RTOL = 1.0e-6
SOLVER_OUTPUT_ATOL = 1.0e-9

# Comparing saved summaries only applies these regression floors.
SUMMARY_MAX_REGRESSION_PCT = 5.0
SUMMARY_MIN_REGRESSION_US = 0.0

# The Tcl and Python engine runners have independent trial defaults.
TCL_REPEAT = 1
TCL_WARMUP = 0
PYTHON_REPEAT = 3
PYTHON_WARMUP = 1
PYTHON_TIMEOUT_SECONDS = 60

# Absolute timing and case-share floors for reporting phase changes.
PHASE_MIN_US = 2_000.0
PHASE_MIN_SHARE = 0.02

CHILD_EXIT_POLL_SECONDS = 0.005

# Relative percentage and absolute magnitude a resource delta must reach.
USAGE_THRESHOLDS = {
    "peak_rss_mib": (10.0, 16.0),
    "minor_page_faults": (25.0, 5_000.0),
    "major_page_faults": (50.0, 100.0),
    "voluntary_context_switches": (50.0, 1_000.0),
    "involuntary_context_switches": (50.0, 1_000.0),
}
