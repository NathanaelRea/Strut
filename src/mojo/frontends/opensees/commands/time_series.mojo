from ..host import CommandHost
from ..args import doubles
from std.pathlib import Path
from solver.time_series import TimeSeriesInput
from tag_types import TimeSeriesTypeTag
from engine_api.case_builder import CaseBuilder
from engine_api.builder.patterns import add_series
from ..args import CommandArgs, expect, require


def _file_values[H: CommandHost](host: H, name: String) raises -> List[Float64]:
    var path = Path(host.input_path(name))
    require(path.exists(), "Path timeSeries file " + name + " could not be resolved")
    var values: List[Float64] = []
    try:
        for token in path.read_text().split():
            values.append(Float64(token))
    except:
        require(False, "Path timeSeries file format for " + name)
    return values^


def _path_series[
    A: CommandArgs, H: CommandHost
](mut s: CaseBuilder, host: H, n: Int, args: A, var series: TimeSeriesInput, start: Int) raises:
    series.type_tag = TimeSeriesTypeTag.Path
    var values: List[Float64] = []
    var times: Optional[List[Float64]] = None
    var values_file = String()
    var times_file = String()
    var has_values = False
    var prepend = False
    var i = start
    while i < n:
        var option = args.word(i)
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
            series.dt = args.number(i)
        elif option in ["-startTime", "-tStart"]:
            series.start_time = args.number(i)
        elif option == "-factor":
            series.factor = args.number(i)
        elif option == "-values":
            var items = args.list(i)
            values = doubles(items, 0, items.count())
            has_values = True
        elif option == "-time":
            var items = args.list(i)
            times = doubles(items, 0, items.count())
        elif option == "-filePath":
            values_file = args.word(i)
        elif option == "-fileTime":
            require(start == 3, "inline Path timeSeries flag -fileTime")
            times_file = args.word(i)
        else:
            require(False, "Path timeSeries flag " + option)
        i += 1

    if times_file != "":
        require(values_file != "", "Path -fileTime without -filePath")
        times = _file_values(host, times_file)
    elif values_file != "":
        require(not has_values and not times, "Path timeSeries mixing -filePath and inline lists")
    if values_file != "":
        values = _file_values(host, values_file)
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


def handle[A: CommandArgs, H: CommandHost](mut s: CaseBuilder, host: H, n: Int, args: A) raises:
    expect(n >= 2, "timeSeries expects a type")
    var kind = args.word(1)
    require(
        kind in ["Constant", "Linear", "Path", "Series", "Trig", "Sine"], "timeSeries type " + kind
    )
    require(n >= 3, kind + " timeSeries without a tag")
    var tag: Int
    try:
        tag = args.integer(2)
    except:
        require(False, kind + " timeSeries without an integer tag")
        return
    _add_series(s, host, n, args, 3, kind, tag)


def inline_series[
    A: CommandArgs, H: CommandHost
](mut s: CaseBuilder, host: H, args: A, index: Int, tag: Int) raises:
    var items = args.list(index)
    var n = items.count()
    expect(n > 0, "inline timeSeries type is required")
    _add_series(s, host, n, items, 1, items.word(0), tag)


def _add_series[
    A: CommandArgs, H: CommandHost
](mut s: CaseBuilder, host: H, n: Int, args: A, start: Int, kind: String, tag: Int) raises:
    var series = TimeSeriesInput()
    series.tag = tag
    if kind in ["Path", "Series"]:
        _path_series(s, host, n, args, series, start)
        return
    if kind in ["Constant", "Linear"]:
        series.type_tag = (
            TimeSeriesTypeTag.Constant if kind == "Constant" else TimeSeriesTypeTag.Linear
        )
        require(
            n == start or (n == start + 2 and args.word(start) == "-factor"),
            kind + " timeSeries form",
        )
        if n == start + 2:
            series.factor = args.number(start + 1)
    elif kind in ["Trig", "Sine"]:
        require(
            n >= start + 3 and (n - start - 3) % 2 == 0,
            "Trig timeSeries expects tag tStart tFinish period and option pairs",
        )
        series.type_tag = TimeSeriesTypeTag.Trig
        series.t_start = args.number(start)
        series.t_finish = args.number(start + 1)
        series.period = args.number(start + 2)
        for i in range(start + 3, n, 2):
            var option = args.word(i)
            if option == "-factor":
                series.factor = args.number(i + 1)
            elif option == "-zeroShift":
                series.zero_shift = args.number(i + 1)
            elif option in ["-shift", "-phaseShift"]:
                series.phase_shift = args.number(i + 1)
            else:
                require(False, "Trig timeSeries flag " + option)
    else:
        require(False, "timeSeries type " + kind)
    add_series(s, series, generated=start == 1)
