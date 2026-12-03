from .stochastic_process import add_process_series
from ..host import CommandHost
from ..args import doubles
from std.pathlib import Path
from std.math import isfinite
from solver.time_series import TimeSeriesInput, waveform_tag
from tag_types import TimeSeriesTypeTag
from engine_api.case_builder import CaseBuilder
from engine_api.builder.patterns import add_series
from ..args import CommandArgs, expect, require


def _decimal_digit(value: UInt8) -> Bool:
    return UInt8(48) <= value <= UInt8(57)


def _file_values[H: CommandHost](host: H, name: String) raises -> List[Float64]:
    var path = Path(host.input_path(name))
    require(path.exists(), "Path timeSeries file " + name + " could not be resolved")
    var contents = path.read_text()
    var bytes = contents.as_bytes()
    var values: List[Float64] = []
    var i = 0
    while i < len(bytes):
        var byte = bytes[i]
        if byte == 32 or UInt8(9) <= byte <= UInt8(13):
            i += 1
            continue
        var start = i
        if byte == 43 or byte == 45:
            i += 1
        var digits = i
        while i < len(bytes) and _decimal_digit(bytes[i]):
            i += 1
        var has_digits = i > digits
        if i < len(bytes) and bytes[i] == 46:
            i += 1
            digits = i
            while i < len(bytes) and _decimal_digit(bytes[i]):
                i += 1
            has_digits = has_digits or i > digits
        if not has_digits:
            break
        if i < len(bytes) and (bytes[i] == 69 or bytes[i] == 101):
            i += 1
            if i < len(bytes) and (bytes[i] == 43 or bytes[i] == 45):
                i += 1
            digits = i
            while i < len(bytes) and _decimal_digit(bytes[i]):
                i += 1
            if i == digits:
                break
        try:
            # Formatted C++ extraction stops at the first unreadable number.
            var value = Float64(StringSlice(unsafe_from_utf8=bytes[start:i]))
            if not isfinite(value):
                break
            values.append(value)
        except:
            break
    return values^


def _path_values[A: CommandArgs](args: A, n: Int, mut index: Int) raises -> List[Float64]:
    var values: List[Float64]
    try:
        var items = args.list(index)
        values = doubles(items, 0, items.count())
        if len(values) != 1:
            return values^
    except:
        values = [args.number(index)]
    while index + 1 < n:
        try:
            values.append(args.number(index + 1))
            index += 1
        except:
            break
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
            values = _path_values(args, n, i)
            has_values = True
        elif option == "-time":
            times = _path_values(args, n, i)
        elif option == "-filePath":
            values_file = args.word(i)
        elif option == "-fileTime":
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
        # The pinned factory omits useLast when constructing explicit-time paths.
        series.use_last = False
    else:
        require(
            has_values and series.has_dt, "Path requires -dt and values or paired time and values"
        )
        if prepend:
            values.insert(0, 0.0)
    add_series(s, series, values^, times^, generated=start != 3)


def _series_kind(kind: String) -> String:
    if kind in [
        "ConstantSeries",
        "LinearSeries",
        "SineSeries",
        "TrigSeries",
        "TriangleSeries",
        "PulseSeries",
        "RampSeries",
        "MPAccSeries",
    ]:
        return String(kind[byte = 0 : kind.byte_length() - 6])
    return kind


def _analytical_positional_count(kind: String) -> Int:
    if kind in ["Constant", "Linear"]:
        return 0
    if waveform_tag(kind) == TimeSeriesTypeTag.Unknown:
        return -1
    return 2 if kind in ["Ramp", "Rectangular"] else 3


def handle[A: CommandArgs, H: CommandHost](mut s: CaseBuilder, host: H, n: Int, args: A) raises:
    expect(n >= 2, "timeSeries expects a type")
    var kind = _series_kind(args.word(1))
    if kind in ["SimulatedRandomProcess", "DiscretizedRandomProcess"]:
        var python = host.python_semantics()
        var tag = args.integer(2) if python else 0
        add_process_series(s, args, 3 if python else 2, kind, tag, python, False)
        return
    var positional = _analytical_positional_count(kind)
    if positional >= 0:
        require(n >= 3 or not host.python_semantics(), kind + " timeSeries without arguments")
        var start = 2
        var tag = 0
        if (n - start - positional) % 2 != 0:
            try:
                tag = args.integer(start)
            except:
                require(False, kind + " timeSeries without an integer tag")
            start += 1
        _add_series(s, host, n, args, start, kind, tag)
    else:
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
    var kind = _series_kind(items.word(0))
    if kind in ["SimulatedRandomProcess", "DiscretizedRandomProcess"]:
        add_process_series(s, items, 1, kind, tag, host.python_semantics(), True)
        return
    var start = 1
    if kind in ["Path", "Series"] and n > 1:
        try:
            _ = items.integer(1)
            start = 2
        except:
            pass
    var positional = _analytical_positional_count(kind)
    if positional >= 0 and (n - 1 - positional) % 2 != 0:
        _ = items.integer(1)
        start = 2
    _add_series(s, host, n, items, start, kind, tag, inline=True)


def _add_series[
    A: CommandArgs, H: CommandHost
](
    mut s: CaseBuilder,
    host: H,
    n: Int,
    args: A,
    start: Int,
    kind: String,
    tag: Int,
    inline: Bool = False,
) raises:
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
            n == start or n == start + 2,
            kind + " timeSeries form",
        )
        if n == start + 2:
            series.factor = args.number(start + 1)
    elif waveform_tag(kind) != TimeSeriesTypeTag.Unknown:
        series.type_tag = waveform_tag(kind)
        var positional = 2 if kind in ["Ramp", "Rectangular"] else 3
        var options = start + positional
        expect(n >= options and (n - options) % 2 == 0, kind + " timeSeries arguments")
        series.t_start = args.number(start)
        if kind == "Ramp":
            series.ramp_duration = args.number(start + 1)
            expect(series.ramp_duration > 0.0, "Ramp duration must be positive")
        else:
            series.t_finish = args.number(start + 1)
        if positional == 3:
            series.period = args.number(start + 2)
        for i in range(options, n, 2):
            var option = args.word(i)
            var value = args.number(i + 1)
            if (option == "-factor" and kind != "MPAcc") or (
                option == "-AFactor" and kind == "MPAcc"
            ):
                series.factor = value
            elif kind == "MPAcc" and option == "-gammaMP":
                series.gamma_mp = value
            elif kind == "MPAcc" and option == "-nuMP":
                series.nu_mp = value
            elif kind == "Ramp" and option == "-smooth":
                expect(0.0 <= value <= 1.0, "Ramp smoothness must be in [0,1]")
                series.smoothness = value
            elif kind == "Ramp" and option == "-offset":
                series.zero_shift = value
            elif kind == "Pulse" and option == "-width":
                series.pulse_width = value
            elif kind in ["Triangle", "Pulse", "Trig", "Sine"]:
                if option == "-zeroShift":
                    series.zero_shift = value
                elif option in ["-shift", "-phaseShift"]:
                    series.phase_shift = value
                else:
                    require(False, kind + " timeSeries flag " + option)
            else:
                require(False, kind + " timeSeries flag " + option)
    else:
        require(False, "timeSeries type " + kind)
    add_series(s, series, generated=inline)
