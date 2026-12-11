from std.ffi import external_call
from std.math import acos, cos, sin, sqrt, isfinite
from std.pathlib import Path
from frontends.opensees.args import expect
from frontends.opensees.commands.fosm import _format
from frontends.opensees.commands.log_file import write_diagnostic
from frontends.opensees.commands.random_variables import (
    RandomVariable,
    ReliabilityTransformation,
    _normal_cdf,
    normal_pdf,
    _normal_quantile,
    exp,
    PI,
)
from .arguments import Raw, TclArgs, result_string
from .reliability_groups import Cutsets


comptime EPSILON = 2.220446049250313e-16


def _seed_system_random():
    external_call["srand", NoneType](UInt32(external_call["time", Int](Int(0))))


def _uniform() -> Float64:
    return Float64(external_call["rand", Int32]()) / 2147483647.0


def _sheppard_sample(first: Float64, second: Float64, angle: Float64) -> Float64:
    if angle <= EPSILON:
        return 0.0
    var sine = sin(angle)
    return exp(
        (-0.5 / sine / sine) * (first * first + second * second - 2.0 * first * second * cos(angle))
    )


def _sheppard(first: Float64, second: Float64, correlation: Float64) -> Float64:
    var begin = acos(correlation)
    var step = (PI - begin) / 1600.0
    var even = 0.0
    var odd = 0.0
    for j in range(1, 800):
        even += _sheppard_sample(first, second, begin + step * Float64(2 * j))
    for j in range(800):
        odd += _sheppard_sample(first, second, begin + step * Float64(2 * j + 1))
    var first_end = _sheppard_sample(first, second, begin)
    var last_end = _sheppard_sample(first, second, PI)
    return step / 3.0 * (first_end + 2.0 * even + 4.0 * odd + last_end) / 2.0 / PI


def _bivariate(first: Float64, second: Float64, correlation: Float64) -> Float64:
    var rho = correlation
    if abs(rho) > 1.0:
        rho = 0.0
    var value: Float64
    if 1.0 - rho <= EPSILON:
        value = _normal_cdf(min(first, second))
    elif 1.0 + rho <= EPSILON:
        value = 1.0 - _normal_cdf(-first) - _normal_cdf(-second) if first + second >= 0 else 0.0
    elif first >= 0.0 and second >= 0.0:
        value = 1.0 + _sheppard(first, second, rho) - _normal_cdf(-first) - _normal_cdf(-second)
    elif first < 0.0 and second < 0.0:
        value = _sheppard(-first, -second, rho)
    elif first < 0.0:
        value = 1.0 - _normal_cdf(-first) - _sheppard(-first, second, -rho)
    else:
        value = 1.0 - _normal_cdf(-second) - _sheppard(first, -second, -rho)
    if value > 1.0:
        return 1.0
    if value < 0.0:
        return 0.0
    return value


def _conditional_marginals(
    var levels: List[Float64], var rho: List[List[Float64]], improved: Bool
) raises -> Float64:
    var n = len(levels)
    if n == 1:
        return _normal_cdf(levels[0])
    if n == 2:
        return _bivariate(levels[0], levels[1], rho[1][0])
    var probability = _normal_cdf(levels[0])
    for i in range(n - 1):
        var cdf = _normal_cdf(levels[i])
        var ratio = normal_pdf(1.0, levels[i]) / cdf
        var variance = ratio * (levels[i] + ratio)
        for j in range(i + 1, n):
            var r = rho[i][j]
            if improved:
                var tail_product = _bivariate(-levels[i], -levels[j], r)
                levels[j] = _normal_quantile(1.0 - (_normal_cdf(-levels[j]) - tail_product) / cdf)
            else:
                levels[j] = (levels[j] + r * ratio) / sqrt(1.0 - r * r * variance)
        probability *= _normal_cdf(levels[i + 1])
        for j in range(i + 1, n - 1):
            var first = rho[i][j]
            for k in range(j + 1, n):
                var second = rho[i][k]
                rho[j][k] = (rho[j][k] - first * second * variance) / sqrt(
                    (1.0 - first * first * variance) * (1.0 - second * second * variance)
                )
    return probability


def _sampled_cdf(
    levels: List[Float64],
    rho: List[List[Float64]],
    sequential: Bool,
    limit: Int,
    tolerance: Float64,
) -> Float64:
    var n = len(levels)
    if n == 1:
        return _normal_cdf(levels[0])
    var cholesky: List[List[Float64]] = []
    for i in range(n):
        cholesky.append(List[Float64](length=i + 1, fill=0.0))
        for j in range(i + 1):
            var dot = 0.0
            for k in range(j):
                dot += cholesky[i][k] * cholesky[j][k]
            var value = (1.0 if i == j else rho[i][j]) - dot
            if i == j:
                if value < -8.0 * EPSILON or (sequential and value <= 8.0 * EPSILON):
                    return 0.0
                cholesky[i][j] = sqrt(max(0.0, value))
            elif cholesky[j][j] == 0.0:
                if abs(value) > 8.0 * EPSILON:
                    return 0.0
            else:
                cholesky[i][j] = value / cholesky[j][j]
    _seed_system_random()
    if not sequential:
        for _ in range(n - 1):
            _ = _uniform()
    var samples = List[Float64](length=n, fill=0.0)
    var sum = 0.0
    var sum_squared = 0.0
    var average = 0.0
    var confidence = _normal_quantile(0.999)
    for i in range(1, limit + 1):
        var product = 1.0
        for j in range(n):
            var shift = 0.0
            for k in range(j):
                shift += cholesky[j][k] * samples[k]
            var residual = levels[j] - shift
            var diagonal = cholesky[j][j]
            var bound: Float64
            if diagonal == 0.0:
                bound = 1.0 if residual > 0.0 else 0.0
            else:
                var standardized = residual / diagonal
                bound = 0.0 if sequential and not isfinite(standardized) else _normal_cdf(
                    standardized
                )
            product *= bound
            if sequential or j < n - 1:
                samples[j] = _normal_quantile(bound * _uniform())
        sum += product
        sum_squared += product * product
        var count = Float64(i)
        average = sum / count
        if i >= 5:
            var variance = max(0.0, sum_squared / count - average * average)
            if sequential:
                if average > 0.0 and sqrt(variance / count) / average < tolerance:
                    break
            elif confidence * sqrt(variance / count) <= tolerance:
                break
    return average


@fieldwise_init
struct SystemOptions(ImplicitlyCopyable):
    var method: String
    var limit: Int
    var tolerance: Float64


@fieldwise_init
struct SystemComponents(Movable):
    var beta: List[Float64]
    var rho: List[List[Float64]]


def _system_probability(
    components: SystemComponents, options: SystemOptions, complement: Bool
) raises -> Float64:
    var levels = components.beta.copy()
    expect(len(levels) > 0, "system analysis requires components")
    if not complement:
        for i in range(len(levels)):
            levels[i] = -levels[i]
    var probability: Float64
    if options.method in ["PCM", "IPCM"]:
        probability = _conditional_marginals(
            levels^, components.rho.copy(), options.method == "IPCM"
        )
        if options.method == "IPCM":
            var inverse = 1.0 - probability
            return inverse if complement else 1.0 - inverse
    else:
        probability = _sampled_cdf(
            levels, components.rho, options.method == "SCIS", options.limit, options.tolerance
        )
    return 1.0 - probability if complement else probability


def _system_bounds(components: SystemComponents, series: Bool) -> Tuple[Float64, Float64]:
    var marginal: List[Float64] = []
    var n = len(components.beta)
    for beta in components.beta:
        marginal.append(1.0 - _normal_cdf(beta))
    if not series:
        var total = 0.0
        var upper = 1.0
        for probability in marginal:
            total += probability
            upper = min(upper, probability)
        return (max(0.0, total - Float64(n - 1)), upper)
    var pairs: List[List[Float64]] = []
    for i in range(n):
        pairs.append(List[Float64](length=n, fill=0.0))
        for j in range(i + 1, n):
            pairs[i][j] = _bivariate(-components.beta[i], -components.beta[j], components.rho[i][j])
    var order = List[Int](length=n, fill=0)
    var used = List[Bool](length=n, fill=False)
    var lower = 1.0
    var upper = 0.0
    var trials = 1
    for i in range(2, n + 2):
        trials = min(trials * i, 500 * n)
    _seed_system_random()
    for _ in range(n):
        _ = _uniform()
    for _ in range(trials):
        for i in range(n):
            used[i] = False
        for i in range(n):
            var selected = Int(_uniform() * Float64(n - 1) + 0.5)
            if used[selected]:
                for j in range(n):
                    if not used[j]:
                        selected = j
                        break
            order[i] = selected
            used[selected] = True
        var low = marginal[order[0]]
        var high = low
        for i in range(1, n):
            var selected = order[i]
            var difference = marginal[selected]
            var maximum = 0.0
            for j in range(i):
                var joint = pairs[selected][order[j]]
                difference -= joint
                maximum = max(maximum, joint)
            low += max(0.0, difference)
            high += marginal[selected] - maximum
        if low >= 0.0:
            lower = min(lower, low)
        if high <= 1.0:
            upper = max(upper, high)
    return (lower, upper)


def _select_cutset(
    all_components: SystemComponents,
    selection: List[Int],
    indices: Dict[Int, Int],
    from_files: Bool,
) raises -> SystemComponents:
    var components = SystemComponents([], [])
    for entry in selection:
        var index = indices[abs(entry)]
        components.beta.append(all_components.beta[index] * (1.0 if entry > 0 else -1.0))
        var row: List[Float64] = []
        for other in selection:
            var second = indices[abs(other)]
            if from_files:
                # The release uses one-based row indices in this file-driven branch.
                expect(
                    0 <= entry < len(all_components.beta) and other > 0,
                    "file-based cutset index out of range",
                )
                row.append(all_components.rho[entry][second])
            else:
                row.append(
                    all_components.rho[index][second]
                    * (1.0 if (entry > 0) == (other > 0) else -1.0)
                )
        components.rho.append(row^)
    return components^


def _cutset_union(
    all_components: SystemComponents,
    cutsets: Cutsets,
    indices: Dict[Int, Int],
    options: SystemOptions,
    from_files: Bool,
) raises -> Tuple[Float64, Float64]:
    var upper = 0.0
    for slot in cutsets.slots:
        if slot:
            var components = _select_cutset(
                all_components, cutsets.components[slot.value()], indices, from_files
            )
            upper += _system_probability(components, options, False)
    var probability = upper
    var count = len(cutsets.insertion_order)
    for size in range(2, count + 1):
        var combination: List[Int] = []
        for i in range(size):
            combination.append(i)
        var sign = -1.0 if size % 2 == 0 else 1.0
        while True:
            var selection: List[Int] = []
            for index in combination:
                for tag in cutsets.components[cutsets.insertion_order[index]]:
                    if tag not in selection:
                        selection.append(tag)
            var components = _select_cutset(all_components, selection, indices, False)
            probability += sign * _system_probability(components, options, False)
            var next = size - 1
            while next >= 0 and combination[next] == count - size + next:
                next -= 1
            if next < 0:
                break
            combination[next] += 1
            for i in range(next + 1, size):
                combination[i] = combination[i - 1] + 1
    return (probability, upper)


def _form_value(interp: Raw, var name: String, var index: String) raises -> Float64:
    var value = external_call["Tcl_GetVar2Ex", Raw](
        interp, name.as_c_string_span().ptr(), index.as_c_string_span().ptr(), Int32(0)
    )
    if Int(value) == 0:
        return -1.0
    var number = 0.0
    if external_call["Tcl_GetDoubleFromObj", Int32](interp, value, Pointer(to=number)) != 0:
        raise Error(result_string(interp))
    return number


def _form_components(
    interp: Raw, variables: Dict[Int, RandomVariable], transform: ReliabilityTransformation
) raises -> SystemComponents:
    var n = len(transform.limit_states)
    var betas = List[Float64](length=n, fill=0.0)
    var alpha: List[List[Float64]] = []
    var rhos: List[List[Float64]] = []
    for _ in range(n):
        alpha.append(List[Float64](length=len(variables), fill=0.0))
        rhos.append(List[Float64](length=n, fill=0.0))
    for tag in transform.limit_states.keys():
        var i = transform.limit_states[tag].index
        betas[i] = _form_value(interp, "betaFORM", String(tag))
        for rv in variables.keys():
            alpha[i][variables[rv].index] = _form_value(interp, "alphaFORM", String(tag, ",", rv))
    for i in range(n):
        for j in range(i + 1, n):
            var dot = 0.0
            for k in range(len(variables)):
                dot += alpha[i][k] * alpha[j][k]
            rhos[i][j] = dot
            rhos[j][i] = dot
    return SystemComponents(betas^, rhos^)


def _file_components(beta_path: String, rho_path: String) raises -> SystemComponents:
    var beta: List[Float64] = []
    for token in Path(beta_path).read_text().split():
        beta.append(Float64(String(token)))
    var data = Path(rho_path).read_text().split()
    var n = len(beta)
    expect(len(data) >= n * n, "system analysis correlation matrix does not match beta file")
    var rho: List[List[Float64]] = []
    for i in range(n):
        var row: List[Float64] = []
        for j in range(n):
            row.append(Float64(String(data[i * n + j])))
        rho.append(row^)
    return SystemComponents(beta^, rho^)


def _report_line(label: String, number: Float64) -> String:
    var line = "#  " + label + ": "
    for _ in range(line.byte_length(), 55):
        line += "."
    return line + " " + _format(number, "%.5e", 12) + "  #\n"


def run_system_analysis(
    interp: Raw,
    args: TclArgs,
    variables: Dict[Int, RandomVariable],
    transformation: ReliabilityTransformation,
    cutsets: Cutsets,
) raises:
    expect(
        args.count() >= 4 and args.count() % 2 == 0,
        "runSystemAnalysis expects output, method and system",
    )
    var method = args.word(2)
    var system = args.word(3)
    expect(method in ["PCM", "IPCM", "MVN", "SCIS"], "unknown system analysis method")
    expect(
        system in ["allInParallel", "allInSeries", "cutsets"], "unknown system analysis topology"
    )
    var limit = 0
    var tolerance = 0.0
    var beta_path = String()
    var rho_path = String()
    for i in range(4, args.count(), 2):
        var option = args.word(i)
        if option == "-Nmax":
            limit = args.integer(i + 1)
            expect(limit > 0, "invalid system analysis Nmax")
        elif option == "-tol":
            tolerance = args.number(i + 1)
        else:
            beta_path = option
            rho_path = args.word(i + 1)
    if limit <= 1:
        limit = 10000 if method == "SCIS" else 200000
    if tolerance <= 0.0 or tolerance >= 1.0:
        tolerance = 1.0e-6
    else:
        tolerance = max(2.0 * EPSILON, tolerance)
    var options = SystemOptions(method.copy(), limit, tolerance)
    var from_files = beta_path.byte_length() > 1 and rho_path.byte_length() > 1
    var components = _file_components(beta_path, rho_path) if from_files else _form_components(
        interp, variables, transformation
    )
    expect(len(components.beta) > 0, "system analysis requires limit state functions or beta data")
    var label = "MVNcdf" if method == "MVN" else method.copy()
    write_diagnostic(String("System Reliability Analysis (", label, ") is running ... \n"))
    var estimate: Float64
    var lower = 0.0
    var upper: Float64
    var title: String
    if system == "cutsets":
        var indices = Dict[Int, Int]()
        if from_files:
            for i in range(len(components.beta)):
                indices[i + 1] = i
            if len(cutsets.components) > 1:
                # The release stops without a report when it tries to combine file-based cutsets.
                return
        else:
            for tag in transformation.limit_states.keys():
                indices[tag] = transformation.limit_states[tag].index
        var cutset_result = _cutset_union(components, cutsets, indices, options, from_files)
        estimate = cutset_result[0]
        upper = cutset_result[1]
        title = "General"
    else:
        var series = system == "allInSeries"
        title = "Series" if series else "Parallel"
        var bounds = _system_bounds(components, series)
        lower = bounds[0]
        upper = bounds[1]
        estimate = _system_probability(components, options, series)
    var border = "#######################################################################\n"
    var blank = "#                                                                     #\n"
    var report = String(
        border,
        blank,
        "#  SYSTEM ANALYSIS RESULTS                                            #\n",
        blank,
    )
    report += _report_line(String(title, " probability failure estimate (", method, ")"), estimate)
    var lowercase = title.lower()
    if system == "cutsets":
        report += _report_line("General upper probability bound", upper)
    else:
        report += _report_line(String("Lower ", lowercase, " probability bound"), lower)
        report += _report_line(String("Upper ", lowercase, " probability bound"), upper)
    Path(args.word(1)).write_text(report + blank + border + "\n\n")
    write_diagnostic("System reliability analysis completed.\n")
