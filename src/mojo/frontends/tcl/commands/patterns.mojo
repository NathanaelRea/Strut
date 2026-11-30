from engine_api.case_builder import CaseBuilder
from ..arguments import Raw, Words, require, word, integer, number, result
from engine_api.builder.patterns import add_linear_series, add_plain_pattern


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "pattern":
        require(n == 4 and word(w, 1) == "Plain")
        var tag = integer(interp, w, 2)
        var series = tag
        if word(w, 3) == "Linear":
            add_linear_series(s, tag)
        else:
            series = integer(interp, w, 3)
        add_plain_pattern(s, tag, series)
        in_pattern = True
    elif command == "::strut_end_pattern":
        in_pattern = False
    elif command == "timeSeries":
        require(n == 3 and word(w, 1) == "Linear")
        add_linear_series(s, integer(interp, w, 2))
