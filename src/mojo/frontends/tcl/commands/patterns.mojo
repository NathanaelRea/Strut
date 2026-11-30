from engine_api.builder.analysis import remove_element, remove_node
from engine_api.builder.loads import remove_sp
from engine_api.case_builder import CaseBuilder
from ..arguments import Raw, Words, expect, require, word, integer, number, result
from engine_api.builder.patterns import (
    add_plain_pattern,
    add_uniform_excitation,
    next_series_tag,
    remove_plain_pattern,
)
from .time_series import handle as handle_time_series, inline_series


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "pattern":
        require(not in_pattern, "nested pattern")
        expect(n >= 2, "pattern type is required")
        var kind = word(w, 1)
        if kind == "UniformExcitation":
            _uniform_excitation(s, interp, n, w)
            return
        require(kind == "Plain", "pattern " + kind)
        expect(n == 4, "pattern Plain expects tag and series")
        var tag = integer(interp, w, 2)
        var series: Int
        try:
            series = Int(word(w, 3))
        except:
            series = next_series_tag(s) if tag in s.patterns_state.series else tag
            inline_series(s, interp, w, 3, series)
        add_plain_pattern(s, tag, series)
        in_pattern = True
    elif command == "::strut_end_pattern":
        in_pattern = False
    elif command == "remove":
        expect(n >= 2, "remove expects an object type")
        var kind = word(w, 1)
        if kind in ["sp", "SPconstraint"]:
            expect(n == 4, "remove " + kind + " expects node and DOF")
            remove_sp(s, integer(interp, w, 2), integer(interp, w, 3))
        else:
            require(
                kind in ["loadPattern", "node", "element", "ele", "parameter"], "remove " + kind
            )
            expect(n == 3, "remove " + kind + " expects a tag")
            var tag = integer(interp, w, 2)
            if kind == "loadPattern":
                remove_plain_pattern(s, tag)
            elif kind == "node":
                remove_node(s, tag)
            elif kind != "parameter":
                remove_element(s, tag)
    elif command == "timeSeries":
        handle_time_series(s, interp, n, w)


def _uniform_excitation(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    expect(
        n >= 6 and n % 2 == 0, "UniformExcitation expects tag direction -accel series ?-vel0 value?"
    )
    var tag = integer(interp, w, 2)
    var direction = integer(interp, w, 3)
    var accel: Optional[Int] = None
    var velocity = 0.0
    for i in range(4, n, 2):
        var option = word(w, i)
        if option == "-accel":
            try:
                accel = Int(word(w, i + 1))
            except:
                var series = next_series_tag(s)
                inline_series(s, interp, w, i + 1, series)
                accel = series
        elif option == "-vel0":
            velocity = number(interp, w, i + 1)
        else:
            require(False, "UniformExcitation option " + option)
    expect(Bool(accel), "UniformExcitation requires -accel")
    add_uniform_excitation(s, tag, direction, accel.value(), velocity)
    result(interp, "")
