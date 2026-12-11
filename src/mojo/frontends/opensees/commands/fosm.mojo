from std.ffi import external_call
from std.math import sqrt, exp
from std.pathlib import Path
from frontends.opensees.args import CommandArgs, expect
from .random_variables import (
    ReliabilityTransformation,
    RandomVariable,
    _normal_quantile,
    reliability_tag_order,
)


trait FosmHost:
    def set_parameter(mut self, tag: Int, value: Float64) raises:
        ...

    def run_evaluator(mut self) raises:
        ...

    def run_evaluator_preserving_namespace(mut self) raises:
        ...

    def evaluate(mut self, expression: String) raises -> Float64:
        ...

    def set_response(
        mut self, name: String, lsf: Int, variable: Optional[Int], value: Float64
    ) raises:
        ...


def _format(value: Float64, var format: String, width: Int) -> String:
    # A fixed-format Float64 can have 309 digits before the decimal point.
    var buffer = Array[Byte, 384](uninitialized=True)
    var size = external_call["strfromd", Int32](
        buffer.unsafe_ptr(), UInt(len(buffer)), format.as_c_string_span().ptr(), value
    )
    var text = String(
        StringSlice(unsafe_from_utf8=Span(unsafe_ptr=buffer.unsafe_ptr(), length=Int(size)))
    )
    return _pad(text, width)


def _pad(var text: String, width: Int) -> String:
    for _ in range(text.byte_length(), width):
        text += " "
    return text^


def _covariance(matrix: List[List[Float64]], left: List[Float64], right: List[Float64]) -> Float64:
    var sum = 0.0
    for i in range(len(left)):
        var weighted = 0.0
        for j in range(len(left)):
            weighted += matrix[i][j] * right[j]
        sum += left[i] * weighted
    return sum


def run_fosm[
    H: FosmHost
](
    mut host: H,
    filename: String,
    variables: Dict[Int, RandomVariable],
    bindings: Dict[Int, Int],
    transformation: ReliabilityTransformation,
    implicit_gradient: Bool = False,
) raises -> String:
    var rv_tags = List[Int](length=len(variables), fill=0)
    for tag in variables.keys():
        expect(tag in bindings, "FOSM requires a parameter for random variable " + String(tag))
        rv_tags[variables[tag].index] = tag
    var report_tags = reliability_tag_order(rv_tags)
    var lsf_tags = _limit_state_tags(transformation)
    var means: List[Float64] = []
    var deviations: List[Float64] = []
    var covariance: List[List[Float64]] = []
    for i in range(len(rv_tags)):
        var tag = rv_tags[i]
        ref rv = variables[tag]
        var mean = rv.mean()
        var deviation = rv.stdv()
        means.append(mean)
        deviations.append(deviation)
        var row = List[Float64](length=len(rv_tags), fill=0.0)
        row[i] = deviation * deviation
        covariance.append(row^)
        host.set_parameter(bindings[tag], mean)
    for entry in transformation.correlations:
        var first = -1
        var second = -1
        for i in range(len(rv_tags)):
            if rv_tags[i] == entry.first:
                first = i
            if rv_tags[i] == entry.second:
                second = i
        expect(first >= 0 and second >= 0, "unknown correlated random variable")
        var value = entry.coefficient * deviations[first] * deviations[second]
        covariance[first][second] = value
        covariance[second][first] = value

    host.run_evaluator()
    var estimates: List[Float64] = []
    for tag in lsf_tags:
        estimates.append(host.evaluate(transformation.limit_states[tag].expression))

    var gradients: List[List[Float64]] = []
    var responses: List[Float64] = []
    var report = String()
    var expression = String()
    var border = String("#######################################################################")
    var blank = String("#                                                                     #")
    for i in range(len(lsf_tags)):
        var lsf = lsf_tags[i]
        expression = transformation.limit_states[lsf].expression
        ref expressions = transformation.limit_states[lsf].gradients
        var gradient: List[Float64] = []
        var norm_squared = 0.0
        for j in range(len(rv_tags)):
            var derivative: Float64
            if implicit_gradient:
                if rv_tags[j] not in expressions:
                    Path(filename).write_text("")
                    return expression^
                derivative = host.evaluate(expressions[rv_tags[j]])
            else:
                var parameter = bindings[rv_tags[j]]
                var step = 0.001 * deviations[j]
                expect(step > 0.0, "zero random variable perturbation")
                host.set_parameter(parameter, means[j] + step)
                var value: Float64
                try:
                    host.run_evaluator()
                    value = host.evaluate(expression)
                finally:
                    host.set_parameter(parameter, means[j])
                derivative = (value - estimates[i]) / step
            gradient.append(derivative)
            var scaled = derivative * deviations[j]
            norm_squared += scaled * scaled
        var deviation = sqrt(max(0.0, _covariance(covariance, gradient, gradient)))
        responses.append(deviation)
        var number_format = "%.5g" if i == 0 else "%.5e"
        report += border + "\n"
        report += (
            "#  FOSM ANALYSIS RESULTS, LIMIT-STATE FUNCTION NUMBER   "
            + _pad(String(lsf), 4)
            + "          #\n"
        )
        report += blank + "\n"
        report += (
            "#  Estimated mean: .................................... "
            + _format(estimates[i], number_format, 12)
            + "  #\n"
        )
        report += (
            "#  Estimated standard deviation: ...................... "
            + _format(deviation, number_format, 12)
            + "  #\n"
        )
        report += (
            blank + "\n#      Rvtag        Importance measure (dgdx*stdv)                    #\n"
        )
        for tag in report_tags:
            var j = variables[tag].index
            var importance = gradient[j] * deviations[j] / sqrt(norm_squared)
            report += "#       " + _pad(String(tag), 3) + "              "
            report += "-" if importance < 0.0 else " "
            report += _format(abs(importance), "%.3e", 11) + "                                 #\n"
        report += blank + "\n" + border + "\n\n\n"
        gradients.append(gradient^)
    report += border + "\n#  RESPONSE CORRELATION COEFFICIENTS                                  #\n"
    report += blank + "\n"
    if len(lsf_tags) <= 1:
        report += "#  Only one limit-state function!                                     #\n"
    else:
        report += "#   gFun   gFun     Correlation                                       #\n"
        for i in range(len(lsf_tags)):
            for j in range(i + 1, len(lsf_tags)):
                var value = _covariance(covariance, gradients[i], gradients[j]) / (
                    responses[i] * responses[j]
                )
                report += (
                    "#    "
                    + _pad(String(lsf_tags[i]), 3)
                    + "    "
                    + _pad(String(lsf_tags[j]), 3)
                    + "     "
                )
                report += "-" if value < 0.0 else " "
                report += (
                    _format(abs(value), "%.7f", 11) + "                                      #\n"
                )
    report += blank + "\n" + border + "\n\n\n"
    Path(filename).write_text(report)
    return expression^


def _limit_state_tags(transformation: ReliabilityTransformation) raises -> List[Int]:
    var tags = List[Int](length=len(transformation.limit_states), fill=0)
    for tag in transformation.limit_states.keys():
        tags[transformation.limit_states[tag].index] = tag
    return tags^


def save_importance_samples[
    H: FosmHost, A: CommandArgs
](
    mut host: H,
    args: A,
    variables: Dict[Int, RandomVariable],
    bindings: Dict[Int, Int],
    transformation: ReliabilityTransformation,
) raises -> String:
    expect(args.count() >= 2, "importance sampling requires an output file")
    var analysis_type = String("failureProbability")
    var target_cov = 0.05
    var max_samples = 1000
    var i = 2
    while i + 1 < args.count():
        var option = args.word(i)
        if option == "-type":
            analysis_type = args.word(i + 1)
        elif option == "-maxNum":
            max_samples = args.integer(i + 1)
        elif option == "-variance":
            expect(args.number(i + 1) == 1.0, "saveGvalues requires unit sampling variance")
        elif option == "-print":
            expect(args.integer(i + 1) == 0, "saveGvalues supports -print 0")
        elif option == "-targetCOV":
            target_cov = args.number(i + 1)
        else:
            raise Error("unknown importance sampling option " + option)
        i += 2
    expect(
        i == args.count()
        and analysis_type in ["saveGvalues", "failureProbability", "responseStatistics"],
        "unsupported importance sampling type",
    )

    var count = len(variables)
    var rv_tags = List[Int](length=count, fill=0)
    var center = List[Float64](length=count, fill=0.0)
    var correlated = len(transformation.cholesky) != 0
    for tag in variables.keys():
        ref rv = variables[tag]
        expect(tag in bindings, "sampling requires a parameter for random variable " + String(tag))
        rv_tags[rv.index] = tag
        var start = rv.mean() if analysis_type == "responseStatistics" else rv.start_value
        center[rv.index] = rv.to_standard_normal(start)
        host.set_parameter(bindings[tag], start)
    if correlated:
        expect(
            len(transformation.cholesky) == count, "changed probability transformation dimension"
        )
        for row in range(count):
            for col in range(row):
                center[row] -= transformation.cholesky[row][col] * center[col]
            center[row] /= transformation.cholesky[row][row]

    var lsf_tags = _limit_state_tags(transformation)
    var expression = String()
    var report = String()
    var point = List[Float64](length=count, fill=0.0)
    # ImportanceSamplingAnalysis initializes the first sample with seed 1.
    external_call["srand", NoneType](UInt32(1))
    var samples = 0
    var mean = List[Float64](length=len(lsf_tags), fill=0.0)
    var total = mean.copy()
    var squares = mean.copy()
    var cov = mean.copy()
    var stdv = mean.copy()
    var current = mean.copy()
    var estimates = analysis_type != "saveGvalues"
    for sample in range(1, max(2, max_samples) + 1):
        samples = sample
        for j in range(count):
            var probability = Float64(external_call["rand", Int32]()) / 2147483647.0
            if probability == 0.0:
                probability = 1.0e-7
            elif probability == 1.0:
                probability = 1.0 - 1.0e-7
            point[j] = center[j] + _normal_quantile(probability)
        for j in range(count):
            var normal = point[j]
            if correlated:
                normal = 0.0
                for k in range(j + 1):
                    normal += transformation.cholesky[j][k] * point[k]
            var tag = rv_tags[j]
            host.set_parameter(
                bindings[tag], variables[tag].from_standard_normal(normal, nataf=correlated)
            )
        var converged = True
        try:
            host.run_evaluator()
        except:
            converged = False
        var weight = 1.0
        if analysis_type == "failureProbability":
            var log_weight = 0.0
            for j in range(count):
                log_weight += center[j] * (0.5 * center[j] - point[j])
            weight = exp(log_weight)
        var highest_cov = 0.0
        for i in range(len(lsf_tags)):
            expression = transformation.limit_states[lsf_tags[i]].expression
            var value = host.evaluate(expression) if converged else -1.0
            if not estimates:
                report += _format(value, "%.6e", 0) + "  "
                continue
            var q = (
                weight if value < 0.0 else 0.0
            ) if analysis_type == "failureProbability" else value
            current[i] = q
            total[i] += q
            squares[i] += q * q
            if total[i] > 0.0:
                mean[i] = total[i] / Float64(sample)
                var ss = squares[i] - mean[i] * total[i]
                cov[i] = sqrt(max(0.0, ss)) / Float64(sample) / mean[i]
                if sample == 1:
                    stdv[i] = 1.0
                elif ss > 0.0:
                    stdv[i] = sqrt(ss / Float64(sample - 1))
            highest_cov = max(highest_cov, cov[i])
        if not estimates:
            report += "\n"
        elif sample >= 2 and highest_cov > 0.0 and highest_cov <= target_cov:
            break

    if estimates:
        var border = String(
            "#######################################################################\n"
        )
        var blank = String(
            "#                                                                     #\n"
        )
        for i in range(len(lsf_tags)):
            report += (
                border
                + "#  SAMPLING ANALYSIS RESULTS, LIMIT-STATE FUNCTION NUMBER   "
                + _pad(String(lsf_tags[i]), 4)
                + "      #\n"
                + blank
            )
            if mean[i] == 0.0:
                report += (
                    "#  Failure did not occur, or zero response!                           #\n"
                )
            elif analysis_type == "failureProbability":
                report += (
                    "#  Reliability index beta: ............................ "
                    + _format(-_normal_quantile(mean[i]), "%.5g", 12)
                    + "  #\n"
                )
                report += (
                    "#  Estimated probability of failure pf_sim: ........... "
                    + _format(mean[i], "%.5g", 12)
                    + "  #\n"
                )
                report += (
                    "#  Number of simulations: ............................. "
                    + _pad(String(samples), 12)
                    + "  #\n"
                )
                report += (
                    "#  Coefficient of variation (of pf): .................. "
                    + _format(cov[i], "%.5g", 12)
                    + "  #\n"
                )
            else:
                report += (
                    "#  Estimated mean: .................................... "
                    + _format(mean[i], "%.5g", 12)
                    + "  #\n"
                )
                report += (
                    "#  Estimated standard deviation: ...................... "
                    + _format(stdv[i], "%.5g", 12)
                    + "  #\n"
                )
            report += blank + border + "\n\n"
        if analysis_type == "responseStatistics":
            report += (
                border
                + "#  RESPONSE CORRELATION COEFFICIENTS                                  #\n"
                + blank
            )
            if len(lsf_tags) == 1:
                report += (
                    "#  Only one limit-state function!                                     #\n"
                )
            else:
                report += (
                    "#   gFun   gFun     Correlation                                       #\n"
                )
                for i in range(len(lsf_tags)):
                    for j in range(i + 1, len(lsf_tags)):
                        var denom = (squares[i] - total[i] * total[i] / Float64(samples)) * (
                            squares[j] - total[j] * total[j] / Float64(samples)
                        )
                        # The upstream cross sum stores only the final product.
                        var corr = (
                            current[i] * current[j] - total[i] * total[j] / Float64(samples)
                        ) / sqrt(denom) if denom > 0 else 0.0
                        report += (
                            "#    "
                            + _pad(String(lsf_tags[i]), 3)
                            + "    "
                            + _pad(String(lsf_tags[j]), 3)
                            + "     "
                            + ("-" if corr < 0.0 else " ")
                            + _format(abs(corr), "%.7f", 11)
                            + "                                      #\n"
                        )
            report += blank + border + "\n\n"
    Path(args.word(1)).write_text(report)
    return expression^
