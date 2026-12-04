from std.math import asin, sqrt
from frontends.opensees.args import expect
from frontends.opensees.commands.form import FormSettings, _dot, run_form
from frontends.opensees.commands.fosm import _format, _limit_state_tags, _pad
from frontends.opensees.commands.log_file import write_diagnostic
from frontends.opensees.commands.random_variables import (
    PI,
    RandomVariable,
    ReliabilityTransformation,
    exp,
)
from .arguments import TclArgs
from .fosm import TclFosmHost
from .system_reliability import _bivariate


def _column(value: Float64, format: String, width: Int) -> String:
    return ("-" if value < 0.0 else " ") + _format(abs(value), format, width)


def run_outcrossing(
    mut host: TclFosmHost,
    args: TclArgs,
    variables: Dict[Int, RandomVariable],
    bindings: Dict[Int, Int],
    transformation: ReliabilityTransformation,
    mut settings: FormSettings,
) raises -> String:
    expect(args.count() >= 2, "runOutCrossingAnalysis requires an output file")
    var start = 0
    var end = 0
    var frequency = 1
    var dt = 0.01
    var koo = False
    var i = 2
    while i < args.count():
        var option = args.word(i)
        i += 1
        if option == "-results":
            expect(i + 3 < args.count(), "-results requires four integers")
            start = args.integer(i)
            end = args.integer(i + 1)
            frequency = args.integer(i + 2)
            _ = args.integer(i + 3)
            i += 4
        elif option == "-littleDt":
            expect(i < args.count(), "-littleDt requires a number")
            dt = args.number(i)
            i += 1
        elif option == "-Koo":
            koo = True
        elif option == "-twoSearches":
            koo = False
            if i < args.count() and args.word(i) == "-integralTolerance":
                expect(i + 1 < args.count(), "-integralTolerance requires a number")
                _ = args.number(i + 1)
                i += 2
            elif i < args.count() and args.word(i) == "-useFirstDesignPoint":
                i += 1
        else:
            raise Error("unknown out-crossing option " + option)
    expect(frequency > 0 and end >= start, "invalid out-crossing step range")
    var count = (end - start) // frequency + 1
    var expression = String()
    var previous = settings.results.copy()
    var blank = String("#                                                                     #\n")
    write_diagnostic("Out-Crossing Analysis is running ... \n")
    try:
        with open(args.word(1), "w") as stream:
            for tag in _limit_state_tags(transformation):
                stream.write(
                    "########################################################R##############\n"
                )
                stream.write(
                    "#  OUT-CROSSING RESULTS, LIMIT-STATE FUNCTION NUMBER      "
                    + _pad(String(tag), 4)
                    + "        #\n"
                    + blank
                )
                stream.write(
                    "#         Reliability    Estimated         Mean         Duration      #\n"
                )
                stream.write(
                    "#           index         failure       out-crossing    of single     #\n"
                )
                stream.write(
                    "#  Time      beta        probability       rate         excursion     #\n"
                    + blank
                )
                var complete = True
                var upper = 0.0
                for _ in range(count):
                    expression = run_form(
                        host, args, variables, bindings, transformation, settings, tag
                    )
                    var first = settings.results[0].copy()
                    if not first.converged:
                        stream.write(
                            "#  First limit-state function did not converge.                     "
                            "  #\n"
                        )
                        complete = False
                        continue
                    var rate: Float64
                    if koo:
                        # TclEvaluator inherits getDt(), which returns zero.
                        var impulse_step = 0.0
                        var shifted = first.alpha.copy()
                        var previous_alpha = 0.0
                        for j in range(len(shifted)):
                            shifted[j] -= dt / impulse_step * (first.alpha[j] - previous_alpha)
                            previous_alpha = first.alpha[j]
                        var rho = -_dot(first.alpha, shifted) / sqrt(_dot(shifted, shifted))
                        rate = (
                            exp(-0.5 * first.beta * first.beta)
                            * (asin(rho) + PI / 2.0)
                            / (2.0 * PI * dt)
                        )
                    else:
                        expression = run_form(
                            host, args, variables, bindings, transformation, settings, tag
                        )
                        ref second = settings.results[0]
                        if not second.converged:
                            stream.write(
                                "#  Second limit-state function did not converge.                  "
                                "    #\n"
                            )
                            complete = False
                        rate = (
                            _bivariate(first.beta, -second.beta, _dot(first.alpha, second.alpha))
                            / dt
                        )
                    upper += rate * 0.0
                    var duration = 999999.0 if abs(rate) < 1.0e-9 else first.probability / rate
                    stream.write(
                        "#  0.00     "
                        + _column(first.beta, "%.7f", 11)
                        + _column(first.probability, "%.4e", 16)
                        + _column(rate, "%.5e", 13)
                        + _column(duration, "%.3e", 10)
                        + "    #\n"
                    )
                if complete:
                    stream.write(
                        blank
                        + blank
                        + "#  ACCUMULATED RESULTS:                                             "
                        "  #\n"
                        + blank
                    )
                    stream.write(
                        "#  Total time T: ...................................... 0.00000       #\n"
                    )
                    var bounded = 1.0 if upper >= 1.0 else upper
                    var approximate = 1.0 - exp(-bounded)
                    stream.write(
                        "#  Upper bound to probability of excursion during T:... "
                        + _format(bounded, "%.5e", 12)
                        + "  #\n"
                    )
                    stream.write(
                        "#  Approximation to true failure probability:.......... "
                        + _format(approximate, "%.5e", 12)
                        + "  #\n"
                    )
                    stream.write(
                        "#  Mean occupancy time: ............................... 0.00000e+00   #\n"
                    )
                    stream.write(
                        "#  Variance of occupancy time: ........................ 0.00000e+00   #\n"
                        + blank
                    )
                    stream.write(
                        "#######################################################################\n\n\n"
                    )
    finally:
        settings.results = previous^
    write_diagnostic("Out-Crossing Analysis completed.\n")
    return expression^
