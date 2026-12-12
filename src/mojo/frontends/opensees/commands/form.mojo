from std.math import acos, inf, pow, sqrt
from std.pathlib import Path
from frontends.opensees.args import CommandArgs, expect
from .fosm import FosmHost, _format, _pad, _limit_state_tags
from .random_variables import (
    RandomVariable,
    ReliabilityTransformation,
    reliability_tag_order,
    _normal_cdf,
    normal_pdf,
    _normal_quantile,
    exp,
    PI,
)


@fieldwise_init
struct FormResult(Copyable, Movable):
    var tag: Int
    var beta: Float64
    var probability: Float64
    var curvature: Float64
    var x: List[Float64]
    var u: List[Float64]
    var alpha: List[Float64]
    var gradient: List[Float64]
    var gradient_norm: Float64
    var converged: Bool


@fieldwise_init
struct SecantSettings(ImplicitlyCopyable):
    var limit: Int
    var tolerance: Float64
    var max_step: Float64


@fieldwise_init
struct ArmijoSettings(ImplicitlyCopyable):
    var base: Float64
    var reductions: Int
    var short_steps: Int


struct FormSettings:
    var implicit_gradient: Bool
    var check_configured: Bool
    var direction: String
    var polak_gamma: Float64
    var polak_delta: Float64
    var merit_configured: Bool
    var secant: Optional[SecantSettings]
    var armijo: Optional[ArmijoSettings]
    var search_configured: Bool
    var curvature_configured: Bool
    var search_curvatures: Optional[Int]
    var step_size: Optional[Float64]
    var limit: Int
    var tolerance_g: Float64
    var tolerance_direction: Float64
    var scale: Float64
    var results: List[FormResult]

    def __init__(out self):
        self.implicit_gradient = False
        self.check_configured = False
        self.direction = ""
        self.polak_gamma = 1.0
        self.polak_delta = 1.0
        self.merit_configured = False
        self.secant = None
        self.armijo = None
        self.search_configured = False
        self.curvature_configured = False
        self.search_curvatures = None
        self.step_size = None
        self.limit = 100
        self.tolerance_g = 1.0e-3
        self.tolerance_direction = 1.0e-3
        self.scale = 0.0
        self.results = []

    def configure[
        A: CommandArgs
    ](mut self, command: String, args: A, evaluator: Bool, gradient: Bool) raises:
        expect(args.count() >= 2, command + " requires a type")
        var kind = args.word(1)
        if command == "searchDirection":
            if kind == "PolakHe":
                expect(args.count() % 2 == 0, "expected PolakHe options and values")
                var gamma = 1.0
                var delta = 1.0
                for i in range(2, args.count(), 2):
                    var option = args.word(i)
                    if option == "-gamma":
                        gamma = args.number(i + 1)
                    elif option == "-delta":
                        delta = args.number(i + 1)
                    else:
                        raise Error("invalid PolakHe option " + option)
                self.polak_gamma = gamma
                self.polak_delta = delta
            else:
                expect(args.count() == 2, "unexpected search direction options")
                expect(kind in ["iHLRF", "GradientProjection"], "unsupported search direction")
                if kind == "GradientProjection":
                    expect(
                        evaluator and self.step_size and self.secant,
                        "GradientProjection requires an evaluator, step size rule and root finding",
                    )
            self.direction = kind
        elif command == "meritFunctionCheck":
            expect(kind in ["AdkZhang", "PolakHe"], "unsupported merit function")
            expect(
                kind != "PolakHe" or self.direction == "PolakHe",
                "PolakHe merit function requires the PolakHe search direction",
            )
            expect(args.count() % 2 == 0, "expected merit function options and values")
            var multi = 2.0
            var add = 10.0
            for i in range(2, args.count(), 2):
                var option = args.word(i)
                if option == "-factor":
                    _ = args.number(i + 1)
                elif kind == "AdkZhang" and option == "-multi":
                    multi = args.number(i + 1)
                elif kind == "AdkZhang" and option == "-add":
                    add = args.number(i + 1)
                else:
                    raise Error("invalid merit function option " + option)
            expect(multi >= 1.0 and add >= 0.0, "invalid AdkZhang multi or add")
            self.merit_configured = True
        elif command == "rootFinding":
            expect(evaluator, "root finding requires a function evaluator")
            expect(kind == "Secant", "unsupported root finding algorithm")
            expect(args.count() % 2 == 0, "expected Secant options and values")
            var secant = SecantSettings(50, 1.0e-3, 1.0)
            for i in range(2, args.count(), 2):
                var option = args.word(i)
                if option == "-maxIter":
                    secant.limit = args.integer(i + 1)
                elif option == "-tol":
                    secant.tolerance = args.number(i + 1)
                elif option == "-maxStepLength":
                    secant.max_step = args.number(i + 1)
                else:
                    raise Error("invalid Secant option " + option)
            self.secant = secant
        elif command == "stepSizeRule":
            if kind == "Armijo":
                expect(
                    evaluator and self.merit_configured,
                    "Armijo requires a function evaluator and merit function check",
                )
                var armijo = ArmijoSettings(0.5, 10, 2)
                var initial = 1.0
                var i = 2
                while i < args.count():
                    var option = args.word(i)
                    if option == "-initial":
                        initial = args.number(i + 1)
                        armijo.short_steps = args.integer(i + 2)
                        i += 3
                        continue
                    if option == "-sphere":
                        _ = args.number(i + 1)
                        _ = args.number(i + 2)
                        _ = args.number(i + 3)
                        i += 4
                        continue
                    if option == "-base":
                        armijo.base = args.number(i + 1)
                    elif option == "-maxNum":
                        armijo.reductions = args.integer(i + 1)
                    elif option == "-print":
                        _ = args.integer(i + 1)
                    else:
                        raise Error("invalid Armijo option " + option)
                    i += 2
                self.step_size = initial
                self.armijo = armijo
            else:
                expect(kind == "Fixed", "unsupported step size rule")
                expect(args.count() in [2, 4], "invalid Fixed step size")
                if args.count() == 4:
                    expect(args.word(2) == "-stepSize", "Fixed expects -stepSize")
                self.step_size = args.number(3) if args.count() == 4 else 1.0
                self.armijo = None
        elif command == "reliabilityConvergenceCheck":
            expect(kind == "Standard", "unsupported reliability convergence check")
            expect(args.count() % 2 == 0, "expected convergence options and values")
            self.tolerance_g = 1.0e-3
            self.tolerance_direction = 1.0e-3
            self.scale = 0.0
            for i in range(2, args.count(), 2):
                var option = args.word(i)
                if option == "-e1":
                    self.tolerance_g = args.number(i + 1)
                elif option == "-e2":
                    self.tolerance_direction = args.number(i + 1)
                elif option == "-scaleValue":
                    self.scale = args.number(i + 1)
                elif option == "-print":
                    _ = args.integer(i + 1)
                else:
                    raise Error("invalid convergence option " + option)
            self.check_configured = True
            try:
                Path("ConvergenceCheckLog.txt").write_text("")
            except:
                # The release can still run if its diagnostic stream cannot be opened.
                pass
        elif command == "findDesignPoint":
            expect(kind == "StepSearch", "unsupported design point algorithm")
            expect(
                evaluator and gradient,
                "design-point algorithm requires function and gradient evaluators",
            )
            expect(
                self.check_configured and self.direction != "" and self.step_size,
                (
                    "design-point algorithm requires a convergence check, search direction and step"
                    " size"
                ),
            )
            expect(args.count() % 2 == 0, "expected design-point options and values")
            self.limit = 100
            for i in range(2, args.count(), 2):
                var option = args.word(i)
                if option == "-maxNumIter":
                    self.limit = args.integer(i + 1)
                elif option == "-printDesignPointX":
                    # SearchWithStepSizeAndStepDirection accepts the filename but only logs to stderr.
                    _ = args.word(i + 1)
                else:
                    raise Error("unsupported design-point option " + option)
            expect(self.limit > 0, "positive maximum iteration count required")
            self.search_configured = True
        else:
            expect(
                kind in ["firstPrincipal", "bySearchAlgorithm"], "unsupported curvature algorithm"
            )
            expect(len(self.results) > 0, "run FORM before selecting a curvature algorithm")
            self.search_curvatures = None
            if kind == "bySearchAlgorithm":
                self.search_curvatures = args.integer(2) if args.count() > 2 else -1
            self.curvature_configured = True


def form_selectors() -> List[String]:
    return [
        "reliabilityConvergenceCheck",
        "searchDirection",
        "meritFunctionCheck",
        "rootFinding",
        "stepSizeRule",
        "findDesignPoint",
        "findCurvatures",
    ]


def _dot(a: List[Float64], b: List[Float64]) -> Float64:
    var value = 0.0
    for i in range(len(a)):
        value += a[i] * b[i]
    return value


def _solve_lower(factor: List[List[Float64]], var values: List[Float64]) -> List[Float64]:
    for j in range(len(factor)):
        for k in range(j):
            values[j] -= factor[j][k] * values[k]
        values[j] /= factor[j][j]
    return values^


def _factor_row(factor: List[List[Float64]], values: List[Float64], j: Int) -> Float64:
    if not len(factor):
        return values[j]
    var value = 0.0
    for k in range(j + 1):
        value += factor[j][k] * values[k]
    return value


def _moment_sensitivity(
    transformation: ReliabilityTransformation,
    variables: Dict[Int, RandomVariable],
    tag: Int,
    x: Float64,
    z: List[Float64],
    u: List[Float64],
    alpha: List[Float64],
    wrt_std: Bool,
) raises -> Float64:
    ref rv = variables[tag]
    var sigma = rv.stdv()
    var dz = rv.cdf_moment_derivative(x, wrt_std) / _unit_pdf(z[rv.index])
    var du = List[Float64](length=len(z), fill=0.0)
    du[rv.index] = dz
    du = _solve_lower(transformation.cholesky, du^)
    if len(transformation.cholesky) and len(transformation.correlations):
        var h = sigma / 200.0
        var factor = transformation.factor(
            variables, tag, 0.0 if wrt_std else h, h if wrt_std else 0.0
        )
        var trial = _solve_lower(factor, z.copy())
        for i in range(len(du)):
            du[i] += (u[i] - trial[i]) / h
    return sigma * _dot(alpha, du)


def _project_to_surface[
    H: FosmHost
](
    mut host: H,
    expression: String,
    g: Float64,
    direction: List[Float64],
    var point: List[Float64],
    settings: SecantSettings,
    mut evaluations: Int,
) raises -> List[Float64]:
    var scale = g if abs(g) > 1.0e-4 else 1.0
    var norm = sqrt(_dot(direction, direction))
    var previous = g
    var perturbation = settings.max_step
    for i in range(settings.limit + 1):
        var current = g
        if i > 0:
            # The reference computes trial x but leaves the evaluator parameters unchanged.
            host.run_evaluator_preserving_namespace()
            current = host.evaluate(expression)
            evaluations += 1
        if abs(current / scale) < settings.tolerance:
            break
        if i + 1 == settings.limit:
            continue
        if i > 0:
            var tangent = (current - previous) / perturbation
            perturbation = -current / tangent
            if abs(perturbation) > settings.max_step:
                perturbation = (perturbation / abs(perturbation)) * settings.max_step
        for j in range(len(point)):
            point[j] -= perturbation * (direction[j] / norm)
        previous = current
    return point^


def _polak_direction(
    u: List[Float64],
    alpha: List[Float64],
    norm: Float64,
    g: Float64,
    gamma: Float64,
    delta: Float64,
) raises -> List[Float64]:
    var a11 = _dot(u, u) / delta
    var a22 = norm * norm / delta
    var a12 = -norm * _dot(u, alpha) / delta
    var positive_g = max(0.0, g)
    var a = 0.5 * (a11 + a22) - a12
    var b = gamma * positive_g - (positive_g - g) + a12 - a22
    expect(a >= 0.0, "negative quadratic term in PolakHe search direction")
    var z = 0.0
    if a >= 1.0e-9:
        z = -b / (2.0 * a)
    if a < 1.0e-9 or z < 0.0 or z > 1.0:
        z = 0.0 if a + b > 0.0 else 1.0
    var direction = u.copy()
    for j in range(len(u)):
        direction[j] = -z * u[j] + (1.0 - z) * norm * alpha[j]
    return direction^


def _unit_pdf(value: Float64) -> Float64:
    return (1.0 / sqrt(2.0 * PI)) * exp(-0.5 * (value * value))


def _transform_tangent(rv: RandomVariable, x: Float64, z: Float64) raises -> Float64:
    var gradient: Float64
    if rv.kind == "normal":
        gradient = rv.b
    elif rv.kind == "lognormal":
        gradient = x * rv.b
    else:
        gradient = _unit_pdf(z) / rv.evaluate("getPDF", x)
    # Both release transformation classes invert Jzx to obtain Jxu.
    return 1.0 / (1.0 / gradient)


def _column(value: Float64, format: String, width: Int) -> String:
    return ("-" if value < 0.0 else " ") + _format(abs(value), format, width)


def _convergence_column(value: Float64, format: String, width: Int) -> String:
    var text = _format(value, format, 0)
    for _ in range(text.byte_length(), width):
        text = " " + text
    return text^


def _log_convergence(value: Float64, direction: Float64, distance: Float64):
    var row = (
        "check1=("
        + _convergence_column(value, "%.3e", 11)
        + "), check2=("
        + _convergence_column(direction, "%.3e", 10)
        + "), dist="
        + _convergence_column(distance, "%.14f", 16)
        + "\n"
    )
    try:
        with open("ConvergenceCheckLog.txt", "a") as stream:
            stream.write(row)
    except:
        pass


def run_form[
    H: FosmHost, A: CommandArgs
](
    mut host: H,
    args: A,
    variables: Dict[Int, RandomVariable],
    bindings: Dict[Int, Int],
    transformation: ReliabilityTransformation,
    mut settings: FormSettings,
    crossing_tag: Optional[Int] = None,
) raises -> String:
    expect(settings.search_configured, "configure a design-point algorithm before running FORM")
    expect(
        crossing_tag or args.count() in [2, 4],
        "runFORMAnalysis expects an output file and optional -relSens",
    )
    ref factor = transformation.cholesky
    expect(
        not len(factor) or len(factor) == len(variables),
        "changed probability transformation dimension",
    )
    var sensitivity = False
    if not crossing_tag and args.count() == 4:
        expect(args.word(2) == "-relSens", "expected -relSens")
        sensitivity = args.integer(3) == 1
    var count = len(variables)
    expect(count > 0, "FORM requires random variables")
    var tags = List[Int](length=count, fill=0)
    for tag in variables.keys():
        expect(tag in bindings, "FORM requires a parameter for each random variable")
        tags[variables[tag].index] = tag
    var report_tags = reliability_tag_order(tags)
    var border = String("#######################################################################")
    var blank = String("#                                                                     #")
    var report = String()
    var expression = String()
    settings.results.clear()
    for lsf in _limit_state_tags(transformation):
        if crossing_tag and lsf != crossing_tag.value():
            continue
        expression = transformation.limit_states[lsf].expression
        ref gradients = transformation.limit_states[lsf].gradients
        var missing_gradient = False
        if settings.implicit_gradient:
            for tag in tags:
                missing_gradient = missing_gradient or tag not in gradients
        var x = List[Float64](length=count, fill=0.0)
        var u = x.copy()
        var alpha = x.copy()
        var last_u = x.copy()
        var last_alpha = x.copy()
        var tangent = x.copy()
        var gradient = x.copy()
        var gradient_norm = 0.0
        var converged = False
        for j in range(count):
            ref rv = variables[tags[j]]
            x[j] = rv.start_value
            u[j] = rv.to_standard_normal(x[j])
            host.set_parameter(bindings[tags[j]], x[j])
        var z = u.copy()
        u = _solve_lower(factor, u^)
        var start = 0.0
        var end = 0.0
        var evaluations = 0
        var steps = 0
        var reductions = 0
        var direction = u.copy()
        for i in range(settings.limit):
            steps = i
            host.run_evaluator()
            end = host.evaluate(expression)
            if i == 0:
                start = end
            if missing_gradient:
                # OpenSees publishes the initial point without a completed iteration.
                end = 0.0
                break
            evaluations += 1
            for j in range(count):
                var parameter = bindings[tags[j]]
                ref rv = variables[tags[j]]
                if settings.implicit_gradient:
                    gradient[j] = host.evaluate(gradients[tags[j]])
                else:
                    var step = 0.001 * rv.stdv()
                    expect(step > 0.0, "zero random variable perturbation")
                    host.set_parameter(parameter, x[j] + step)
                    var perturbed: Float64
                    try:
                        host.run_evaluator()
                        perturbed = host.evaluate(expression)
                    finally:
                        host.set_parameter(parameter, x[j])
                    evaluations += 1
                    gradient[j] = (perturbed - end) / step
                tangent[j] = _transform_tangent(rv, x[j], rv.to_standard_normal(x[j]))
                alpha[j] = gradient[j] * tangent[j]
            if len(factor):
                for j in range(count):
                    var derivative = 0.0
                    for k in range(j, count):
                        derivative += (factor[k][j] * tangent[k]) * gradient[k]
                    alpha[j] = derivative
            gradient_norm = sqrt(_dot(alpha, alpha))
            expect(gradient_norm > 0.0, "zero FORM gradient")
            var inverse = -1.0 / gradient_norm
            for j in range(count):
                alpha[j] *= inverse
            var beta = _dot(alpha, u)
            var distance = sqrt(_dot(u, u))
            var normalizer = max(1.0, distance)
            var transverse = 0.0
            for j in range(count):
                var component = (u[j] - beta * alpha[j]) / normalizer
                transverse += component * component
            var scale = settings.scale if settings.scale != 0.0 else start
            var error = abs(end / scale) if scale != 0 else abs(end)
            var direction_error = sqrt(transverse)
            _log_convergence(error, direction_error, distance)
            converged = (
                error < settings.tolerance_g and direction_error < settings.tolerance_direction
            )
            if converged or i == settings.limit - 1:
                break
            for j in range(count):
                last_u[j] = u[j]
                last_alpha[j] = alpha[j]
                direction[j] = (end / gradient_norm + beta) * alpha[j] - u[j]
            var step_size = settings.step_size.value()
            if settings.direction == "PolakHe":
                direction = _polak_direction(
                    u, alpha, gradient_norm, end, settings.polak_gamma, settings.polak_delta
                )
            elif settings.direction == "GradientProjection":
                var trial = u.copy()
                for j in range(count):
                    if i == 0:
                        direction[j] = -direction[j]
                    else:
                        trial[j] += step_size * (beta * alpha[j] - u[j])
                        direction[j] = -gradient_norm * alpha[j]
                var projected = _project_to_surface(
                    host, expression, end, direction, trial^, settings.secant.value(), evaluations
                )
                for j in range(count):
                    direction[j] = (projected[j] - u[j]) / step_size
            if settings.armijo and i + 1 > settings.armijo.value().short_steps:
                ref armijo = settings.armijo.value()
                # The release applies each reduction as another increment without a merit test.
                while True:
                    reductions += 1
                    var reduced = pow(armijo.base, Float64(reductions))
                    for j in range(count):
                        u[j] += reduced * direction[j]
                    if reductions > armijo.reductions:
                        break
            else:
                for j in range(count):
                    u[j] += step_size * direction[j]
            for j in range(count):
                z[j] = _factor_row(factor, u, j)
                x[j] = variables[tags[j]].from_standard_normal(z[j], nataf=len(factor) != 0)
                host.set_parameter(bindings[tags[j]], x[j])
        var beta = _dot(alpha, u)
        var probability = 1.0 - _normal_cdf(beta)
        var curvature = 0.0
        if steps > 0:
            for j in range(count):
                last_u[j] = u[j] - last_u[j]
            var distance = sqrt(_dot(last_u, last_u))
            if distance > 0.0:
                curvature = acos(_dot(last_alpha, alpha)) / distance
                if _dot(last_alpha, last_u) < 0.0:
                    curvature = -curvature
        settings.results.append(
            FormResult(
                lsf,
                beta,
                probability,
                curvature,
                x.copy(),
                u.copy(),
                alpha.copy(),
                gradient^,
                gradient_norm,
                converged,
            )
        )
        if crossing_tag:
            continue
        host.set_response("betaFORM", lsf, None, beta)
        host.set_response("pfFORM", lsf, None, probability)
        host.set_response("curvatureFORM", lsf, None, curvature)
        report += (
            border
            + "\n#  FORM ANALYSIS RESULTS, LIMIT-STATE FUNCTION NUMBER "
            + _pad(String(lsf), 4)
            + "            #\n"
            + blank
            + "\n"
        )
        if missing_gradient:
            report += (
                "#  No convergence!                                                    #\n"
                "#  Results shown for last iteration of analysis                       #\n"
            )
        # The reference leaves the stream in fixed mode after each parameter table.
        # Setting scientific as well prints the later failure probabilities in hexadecimal.
        var later = len(settings.results) > 1
        var scalar_format = String("%.5f" if later else "%.5g")
        report += (
            "#  Limit-state function value at start point: ......... "
            + _format(start, scalar_format, 12)
            + "  #\n"
        )
        report += (
            "#  Limit-state function value at end point: ........... "
            + _format(end, scalar_format, 12)
            + "  #\n"
        )
        report += (
            "#  Number of steps: ................................... "
            + _pad(String(steps), 12)
            + "  #\n"
        )
        report += (
            "#  Number of g-function evaluations: .................. "
            + _pad(String(evaluations), 12)
            + "  #\n"
        )
        report += (
            "#  Reliability index beta: ............................ "
            + _format(beta, scalar_format, 12)
            + "  #\n"
        )
        report += (
            "#  FO approx. probability of failure, pf1: ............ "
            + _format(probability, "%a" if later else "%.5e", 12)
            + "  #\n"
        )
        report += (
            blank + "\n# rvtag   x*          u*         alpha    gamma    delta    eta       #\n"
        )
        var gamma = alpha.copy()
        if len(factor) and not missing_gradient:
            # OpenSees evaluates the two Jacobians at the forward and inverse
            # transforms. Some marginal distributions lose precision on the round trip.
            for j in range(count):
                var column = List[Float64](length=count, fill=0.0)
                var forward_z = _factor_row(factor, u, j)
                column[j] = 1.0 / _transform_tangent(variables[tags[j]], x[j], forward_z)
                column = _solve_lower(factor, column^)
                var squared_norm = 0.0
                for k in range(j + 1):
                    var entry = factor[j][k] * tangent[j]
                    squared_norm += entry * entry
                gamma[j] = sqrt(squared_norm) * _dot(column, alpha)
            var length = sqrt(_dot(gamma, gamma))
            for j in range(count):
                gamma[j] /= length
        for tag in report_tags:
            var j = variables[tag].index
            host.set_response("alphaFORM", lsf, tag, alpha[j])
            host.set_response("gammaFORM", lsf, tag, gamma[j])
            host.set_response("designPointXFORM", lsf, tag, x[j])
            host.set_response("designPointUFORM", lsf, tag, u[j])
            report += (
                "#  "
                + _pad(String(tag), 3)
                + " "
                + _column(x[j], "%.3e", 11)
                + _column(u[j], "%.3e", 11)
                + _column(alpha[j], "%.5f", 8)
                + _column(gamma[j], "%.5f", 8)
            )
            if sensitivity:
                var delta = _moment_sensitivity(
                    transformation, variables, tag, x[j], z, u, alpha, False
                )
                var eta = _moment_sensitivity(
                    transformation, variables, tag, x[j], z, u, alpha, True
                )
                report += _column(delta, "%.5f", 8) + _column(eta, "%.5f", 8)
            else:
                report += "    -        -    "
            report += "   #\n"
        report += blank + "\n" + border + "\n\n\n"
    if not crossing_tag:
        Path(args.word(1)).write_text(report)
    return expression^


def run_sorm[
    H: FosmHost, A: CommandArgs
](mut host: H, args: A, settings: FormSettings, fitted: Dict[Int, List[Float64]] = {},) raises:
    expect(args.count() == 2, "runSORMAnalysis expects an output file")
    expect(
        (settings.curvature_configured or len(fitted) > 0) and len(settings.results) > 0,
        "run FORM and select a curvature algorithm before SORM",
    )
    var border = String("#######################################################################")
    var blank = String("#                                                                     #")
    var report = String()
    for result in settings.results:
        var denominator = _normal_cdf(-result.beta)
        expect(denominator != 0.0, "SORM denominator zero due to too large reliability index")
        var psi = normal_pdf(1.0, result.beta) / denominator
        var curvature = result.curvature if result.curvature == result.curvature else 0.0
        var probability = result.probability
        var count = 1
        if result.tag in fitted:
            count = len(fitted[result.tag])
            for kappa in fitted[result.tag]:
                probability /= sqrt(1.0 + psi * kappa)
        elif settings.search_curvatures:
            count = settings.search_curvatures.value()
            # CurvaturesBySearchAlgorithm uses zero-filled previous FORM iterates.
            # Each measured curvature is acos(0) divided by their zero distance.
            if count > 0:
                probability /= sqrt(1.0 + psi * inf[DType.float64]())
        else:
            probability /= sqrt(1.0 + psi * curvature)
        var beta = -_normal_quantile(probability)
        host.set_response("betaSORM", result.tag, None, beta)
        host.set_response("pfSORM", result.tag, None, probability)
        report += (
            border
            + "\n#  SORM ANALYSIS RESULTS, LIMIT-STATE FUNCTION NUMBER "
            + _pad(String(result.tag), 4)
            + "            #\n"
        )
        report += (
            "#  (Curvatures found from search algorithm.)                          #\n"
            + blank
            + "\n"
        )
        report += (
            "#  Number of principal curvatures used: ............... "
            + _pad(String(count), 12)
            + "  #\n"
        )
        report += (
            "#  Reliability index beta (impr. Breitung's formula):.. "
            + _format(beta, "%.5g", 12)
            + "  #\n"
        )
        report += (
            "#  Corresponding estimated probability of failure pf2:.."
            + _format(probability, "%.5g", 12)
            + "  #\n"
        )
        report += blank + "\n" + border + "\n\n\n"
    Path(args.word(1)).write_text(report)
