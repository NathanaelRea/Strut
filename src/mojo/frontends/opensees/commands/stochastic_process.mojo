from std.ffi import _Global, external_call
from std.math import sqrt
from engine_api.case_builder import CaseBuilder
from engine_api.builder.patterns import add_series
from solver.stochastic_process import (
    MODULATOR_SIZE,
    PROCESS_PI,
    ProcessFilter,
    ProcessModulator,
    ProcessSpectrum,
)
from solver.time_series import TimeSeriesInput
from tag_types import TimeSeriesTypeTag
from ..args import CommandArgs, expect
from .random_variables import _normal_quantile


def definition_commands() -> List[String]:
    return ["filter", "modulatingFunction", "spectrum", "randomNumberGenerator"]


def _initial_generator_state() -> Bool:
    return False


comptime _generator_initialized = _Global[
    StorageType=Bool, name="StrutStochasticGenerator", init_fn=_initial_generator_state
]


def _seed_generator() raises:
    _generator_initialized.get_or_create_ptr()[] = True
    var seconds = external_call["time", Int](Int(0))
    external_call["srand", NoneType](UInt32(seconds))


def _uniform() -> Float64:
    return Float64(external_call["rand", Int32]()) / 2147483647.0


def define_process[
    A: CommandArgs
](mut s: CaseBuilder, command: String, args: A, python: Bool) raises:
    ref definitions = s.stochastic
    var n = args.count()
    if command == "randomNumberGenerator":
        expect(n >= 2 and args.word(1) == "CStdLib", "expected CStdLib random number generator")
        _seed_generator()
        definitions.generator_defined = True
        return
    expect(n >= 3, command + " expects a tag and type")
    var tag = args.integer(1)
    var kind = args.word(2)
    if command == "filter":
        expect(tag not in definitions.filters, "duplicate filter tag")
        expect(n >= 5, "filter expects period and damping")
        var filter_kind = 0
        if kind == "standardVelocity":
            filter_kind = 1
        elif kind == "standardAcceleration":
            filter_kind = 2
        elif kind == "Koo":
            filter_kind = 3
        else:
            expect(kind in ["standard", "standardDisplacement"], "unknown filter " + kind)
        definitions.filters[tag] = ProcessFilter(filter_kind, args.number(3), args.number(4))
        return
    if command == "modulatingFunction":
        expect(n >= 4, "modulatingFunction expects a filter tag")
        expect(tag not in definitions.modulators, "duplicate modulatingFunction tag")
        var filter_tag = args.integer(3)
        expect(filter_tag in definitions.filters, "unknown modulating function filter")
        var mod_kind: Int
        var count: Int
        if kind == "constant":
            mod_kind = 0
            count = 1
        elif kind == "gamma":
            mod_kind = 1
            count = 3
        elif kind == "trapezoidal":
            mod_kind = 2
            count = 5
        else:
            expect(kind == "Koo", "unknown modulatingFunction " + kind)
            mod_kind = 3
            count = 2
        expect(n >= 4 + count, "missing modulatingFunction arguments")
        var data = SIMD[DType.float64, 8](0)
        for i in range(count):
            data[i] = args.number(4 + i)
        definitions.modulators[tag] = ProcessModulator(
            mod_kind, definitions.filters[filter_tag], data
        )
        return
    expect(tag not in definitions.spectra, "duplicate spectrum tag")
    var spectrum_kind: Int
    var count: Int
    if kind == "narrowband":
        spectrum_kind = 0
        count = 3
    elif kind == "jonswap":
        spectrum_kind = 1
        count = 5
    else:
        expect(kind == "points", "unknown spectrum " + kind)
        spectrum_kind = 2
        count = n - 3
        expect(
            count >= (4 if python else 2) and (python or count % 2 == 0),
            "points expects frequency and amplitude pairs",
        )
        count -= count % 2
    expect(n >= 3 + count, "missing spectrum arguments")
    var data: List[Float64] = []
    for i in range(count):
        data.append(args.number(3 + i))
    definitions.spectra[tag] = ProcessSpectrum(spectrum_kind, data^)


def add_process_series[
    A: CommandArgs
](
    mut s: CaseBuilder,
    args: A,
    start: Int,
    kind: String,
    tag: Int,
    python: Bool,
    generated: Bool,
) raises:
    var n = args.count()
    var series = TimeSeriesInput()
    series.tag = tag
    if kind == "SimulatedRandomProcess":
        expect(n >= start + 3, "simulated process expects spectrum, mean and interval count")
        var spectrum_tag = args.integer(start)
        expect(spectrum_tag in s.stochastic.spectra, "unknown spectrum")
        expect(python or s.stochastic.generator_defined, "random number generator is required")
        series.type_tag = TimeSeriesTypeTag.SimulatedRandomProcess
        series.zero_shift = args.number(start + 1)
        var count = args.integer(start + 2)
        expect(count > 0, "frequency interval count must be positive")
        if not _generator_initialized.get_or_create_ptr()[]:
            _seed_generator()
        ref spectrum = s.stochastic.spectra[spectrum_tag]
        var spacing = (spectrum.maximum() - spectrum.data[0]) / Float64(count)
        var phases: List[Float64] = []
        for _ in range(count):
            phases.append(2.0 * PROCESS_PI * _uniform())
        var coefficients: List[Float64] = []
        for i in range(count):
            var frequency = (Float64(i) + 0.5) * spacing + spectrum.data[0]
            var probability = _uniform()
            if probability == 0.0:
                probability = 0.0000001
            elif probability == 1.0:
                probability = 0.9999999
            var normal = _normal_quantile(probability)
            coefficients.append(frequency)
            coefficients.append(phases[i])
            coefficients.append(sqrt(2.0 * spectrum.amplitude(frequency) * spacing) * normal)
        add_series(s, series, coefficients^, generated=generated)
        return
    expect(n >= start + 3, "discretized process expects mean, maximum deviation and modulators")
    series.type_tag = TimeSeriesTypeTag.DiscretizedRandomProcess
    series.zero_shift = args.number(start)
    series.factor = args.number(start + 1)
    var values: List[Float64] = []
    for i in range(start + 2, n):
        var mod_tag = args.integer(i)
        expect(mod_tag in s.stochastic.modulators, "unknown modulating function")
        var modulator = s.stochastic.modulators[mod_tag]
        values.append(Float64(modulator.kind))
        values.append(Float64(modulator.filter.kind))
        values.append(modulator.filter.frequency)
        values.append(modulator.filter.damping)
        for j in range(5):
            values.append(modulator.data[j])
        series.modulator_count += 1
    add_series(s, series, values^, generated=generated)


def bind_process_parameter[A: CommandArgs](mut s: CaseBuilder, tag: Int, args: A) raises:
    var pattern_tag = args.integer(3)
    expect(pattern_tag in s.patterns_state.load_queries, "unknown load pattern")
    var series_tag = s.patterns_state.load_queries[pattern_tag].time_series
    expect(series_tag in s.patterns_state.series, "unknown pattern time series")
    ref definition = s.patterns_state.series[series_tag]
    expect(
        definition.input.type_tag == TimeSeriesTypeTag.DiscretizedRandomProcess,
        "kick-in time requires a discretized random process",
    )
    var kick = Float64(args.token(6))
    var number = Int(args.token(7))
    expect(number > 0, "random process variable number must be positive")
    if not definition.times:
        definition.times = List[Float64]()
    ref times = definition.times.value()
    while len(times) < number:
        times.append(0.0)
    times[number - 1] = kick
    s.stochastic.parameters[tag] = (pattern_tag, number)
    s.analysis_state.parameter_values[tag] = 0.0


def set_process_parameter(mut s: CaseBuilder, tag: Int, value: Float64) raises:
    var (pattern_tag, number) = s.stochastic.parameters[tag]
    expect(pattern_tag in s.patterns_state.load_queries, "unknown load pattern")
    var series_tag = s.patterns_state.load_queries[pattern_tag].time_series
    ref definition = s.patterns_state.series[series_tag]
    expect(
        definition.input.type_tag == TimeSeriesTypeTag.DiscretizedRandomProcess,
        "kick-in time requires a discretized random process",
    )
    var index = MODULATOR_SIZE * definition.input.modulator_count + number - 1
    while len(definition.values) <= index:
        definition.values.append(0.0)
    definition.values[index] = value
