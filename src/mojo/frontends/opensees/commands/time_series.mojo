from std.ffi import external_call
from std.pathlib import Path
from std.os.path import dirname
from solver.time_series import TimeSeriesInput
from tag_types import TimeSeriesTypeTag
from engine_api.case_builder import CaseBuilder
from engine_api.builder.patterns import add_series
from frontends.tcl.arguments import (
    Raw,
    Words,
    eval,
    expect,
    integer,
    number,
    require,
    result_string,
    word,
)


def _list_items(interp: Raw, w: Words, index: Int) raises -> Tuple[Int, Words]:
    var count = 0
    var items = w
    expect(
        external_call["Tcl_ListObjGetElements", Int32](
            interp, w[unsafe_offset=index], Pointer(to=count), Pointer(to=items)
        )
        == 0,
        result_string(interp),
    )
    return (count, items)


def _number_list(interp: Raw, w: Words, index: Int) raises -> List[Float64]:
    var (count, items) = _list_items(interp, w, index)
    var values: List[Float64] = []
    for i in range(count):
        values.append(number(interp, items, i))
    return values^


def _file_values(interp: Raw, name: String) raises -> List[Float64]:
    var path = Path(name)
    if not name.startswith("/"):
        expect(
            eval(interp, "file normalize [file dirname [info script]]") == 0, result_string(interp)
        )
        var directory = Path(result_string(interp))
        while True:
            var candidate = directory / name
            if candidate.exists():
                path = candidate
                break
            var parent = Path(dirname(String(directory)))
            if String(parent) == String(directory):
                break
            directory = parent
    require(path.exists(), "Path timeSeries file " + name + " could not be resolved")
    var values: List[Float64] = []
    try:
        for token in path.read_text().split():
            values.append(Float64(token))
    except:
        require(False, "Path timeSeries file format for " + name)
    return values^


def _path_series(
    mut s: CaseBuilder, interp: Raw, n: Int, w: Words, var series: TimeSeriesInput, start: Int
) raises:
    series.type_tag = TimeSeriesTypeTag.Path
    var values: List[Float64] = []
    var times: Optional[List[Float64]] = None
    var values_file = String()
    var times_file = String()
    var has_values = False
    var prepend = False
    var i = start
    while i < n:
        var option = word(w, i)
        i += 1
        if option == "-useLast":
            series.use_last = True
            continue
        if option == "-prependZero":
            prepend = True
            continue
        require(i < n, "Path timeSeries option form " + option)
        if option in ["-dt", "-dT"]:
            series.has_dt = True
            series.dt = number(interp, w, i)
        elif option in ["-startTime", "-tStart"]:
            series.start_time = number(interp, w, i)
        elif option == "-factor":
            series.factor = number(interp, w, i)
        elif option == "-values":
            values = _number_list(interp, w, i)
            has_values = True
        elif option == "-time":
            times = _number_list(interp, w, i)
        elif option == "-filePath":
            values_file = word(w, i)
        elif option == "-fileTime":
            require(start == 3, "inline Path timeSeries flag -fileTime")
            times_file = word(w, i)
        else:
            require(False, "Path timeSeries flag " + option)
        i += 1

    if times_file != "":
        require(values_file != "", "Path -fileTime without -filePath")
        times = _file_values(interp, times_file)
    elif values_file != "":
        require(not has_values and not times, "Path timeSeries mixing -filePath and inline lists")
    if values_file != "":
        values = _file_values(interp, values_file)
        has_values = True
    if times:
        require(
            has_values and len(times.value()) == len(values), "Path requires paired time and values"
        )
    else:
        require(
            has_values and series.has_dt, "Path requires -dt and values or paired time and values"
        )
        if prepend:
            values.insert(0, 0.0)
    add_series(s, series, values^, times^, generated=start == 1)


def handle(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    expect(n >= 2, "timeSeries expects a type")
    var kind = word(w, 1)
    require(
        kind in ["Constant", "Linear", "Path", "Series", "Trig", "Sine"], "timeSeries type " + kind
    )
    require(n >= 3, kind + " timeSeries without a tag")
    var tag: Int
    try:
        tag = integer(interp, w, 2)
    except:
        require(False, kind + " timeSeries without an integer tag")
        return
    _add_series(s, interp, n, w, 3, kind, tag)


def inline_series(mut s: CaseBuilder, interp: Raw, w: Words, index: Int, tag: Int) raises:
    var (n, items) = _list_items(interp, w, index)
    expect(n > 0, "inline timeSeries type is required")
    _add_series(s, interp, n, items, 1, word(items, 0), tag)


def _add_series(
    mut s: CaseBuilder, interp: Raw, n: Int, w: Words, start: Int, kind: String, tag: Int
) raises:
    var series = TimeSeriesInput()
    series.tag = tag
    if kind in ["Path", "Series"]:
        _path_series(s, interp, n, w, series, start)
        return
    if kind in ["Constant", "Linear"]:
        series.type_tag = (
            TimeSeriesTypeTag.Constant if kind == "Constant" else TimeSeriesTypeTag.Linear
        )
        require(
            n == start or (n == start + 2 and word(w, start) == "-factor"),
            kind + " timeSeries form",
        )
        if n == start + 2:
            series.factor = number(interp, w, start + 1)
    elif kind in ["Trig", "Sine"]:
        require(
            n >= start + 3 and (n - start - 3) % 2 == 0,
            "Trig timeSeries expects tag tStart tFinish period and option pairs",
        )
        series.type_tag = TimeSeriesTypeTag.Trig
        series.t_start = number(interp, w, start)
        series.t_finish = number(interp, w, start + 1)
        series.period = number(interp, w, start + 2)
        for i in range(start + 3, n, 2):
            var option = word(w, i)
            if option == "-factor":
                series.factor = number(interp, w, i + 1)
            elif option == "-zeroShift":
                series.zero_shift = number(interp, w, i + 1)
            elif option in ["-shift", "-phaseShift"]:
                series.phase_shift = number(interp, w, i + 1)
            else:
                require(False, "Trig timeSeries flag " + option)
    else:
        require(False, "timeSeries type " + kind)
    add_series(s, series, generated=start == 1)
