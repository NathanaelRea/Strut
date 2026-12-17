"""GUI service policy thresholds: recording warnings, polling and time limits.

Plain constants only. This module imports nothing from the package, so every
layer may import it. `engine/probe.py` runs inside the analysis child process
and keeps its own wait intervals.
"""

# Fibre recording cost warning (`domain.fiber_warning`).
FIBER_ESTIMATED_NS_PER_VALUE = 207.9
# Warn when the whole run is estimated to spend longer than this recording fibres.
FIBER_WARN_TOTAL_MS = 60_000
# Otherwise warn when one step is estimated to spend this long recording fibres.
FIBER_WARN_STEP_MS = 50
# Warn when total (or per-100-step) fibre storage exceeds this.
FIBER_WARN_BYTES = 128 * 1024**2

# Recording plan warnings for estimated storage, time and unknown costs.
RECORDING_WARN_BYTES = 128 * 1024**2
RECORDING_WARN_DURATION_MS = 20_000
RECORDING_WARN_UNKNOWN_ELEMENTS = 5_000

# Long-poll wait for new run events or frames before answering unchanged.
STREAM_WAIT_S = 1

# Engine child process supervision (`engine/strut_cli.py`).
CHILD_SELECT_S = 0.1
CHILD_TERMINATE_GRACE_S = 0.5
COUPON_TIMEOUT_S = 4
# Mode computation checks memory this often and stops when the child holds at
# least MODAL_RSS_FLOOR_KIB while the system has less than
# MODAL_AVAILABLE_FLOOR_KIB available (both in /proc kB units).
MODAL_MEMORY_CHECK_S = 0.1
MODAL_RSS_FLOOR_KIB = 1024**2
MODAL_AVAILABLE_FLOOR_KIB = 2 * 1024**2

# Reading the checkout revision for telemetry.
GIT_REVISION_TIMEOUT_S = 2
