from solver.profile import (
    AnalysisProfile,
    PROFILE_FRAME_RECORDERS,
    PROFILE_FRAME_SOLVE,
    PROFILE_FRAME_TOTAL,
)
from std.os import getenv
from std.time import perf_counter_ns


def main() raises:
    var output = getenv("STRUT_TEST_PROFILE_DIR")
    var start = Int(perf_counter_ns())
    var profile = AnalysisProfile(True, start)
    profile.open_together(PROFILE_FRAME_TOTAL, PROFILE_FRAME_SOLVE)
    profile.open[False](PROFILE_FRAME_TOTAL)
    profile.open(PROFILE_FRAME_RECORDERS)
    profile.close(PROFILE_FRAME_RECORDERS)
    profile.close_together(PROFILE_FRAME_SOLVE, PROFILE_FRAME_TOTAL)
    profile.write(output + "/enabled.json", (Int(perf_counter_ns()) - start) // 1000)

    var disabled = AnalysisProfile()
    disabled.open(PROFILE_FRAME_TOTAL)
    disabled.close(PROFILE_FRAME_TOTAL)
    disabled.write(output + "/disabled.json", 0)
