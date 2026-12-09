comptime _ANALYSIS_FAILURE_PREFIX = "analysis failed: "


def analysis_failure(detail: String) -> Error:
    return Error(String(_ANALYSIS_FAILURE_PREFIX, detail))
