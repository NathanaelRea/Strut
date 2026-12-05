comptime _ANALYSIS_FAILURE_PREFIX = "analysis failed: "


def analysis_failure(detail: String) -> Error:
    return Error(String(_ANALYSIS_FAILURE_PREFIX, detail))


def is_analysis_failure(error: Error) -> Bool:
    return String(error).startswith(_ANALYSIS_FAILURE_PREFIX)
