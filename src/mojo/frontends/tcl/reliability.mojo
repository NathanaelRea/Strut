from frontends.opensees.commands.random_variables import _normal_cdf, _normal_quantile, normal_pdf
from frontends.opensees.commands.random_variables import (
    ReliabilityTransformation,
    RandomVariable,
    random_variable_command,
    reliability_definition_commands,
    reliability_start_point,
    reliability_random_generator,
    rv_commands,
)
from std.ffi import external_call
from frontends.opensees.args import expect
from .fosm import TclFosmHost, eval_lsf
from frontends.opensees.commands.form import FormSettings, form_selectors, run_form, run_sorm
from frontends.opensees.commands.fosm import run_fosm, save_importance_samples
from .arguments import Raw, Words, TclArgs, register, result, result_string, word
from .reliability_sampling import run_gfun_visualization, run_monte_carlo_response
from .reliability_hessian import configure_hessian, fit_curvatures, write_standalone_hessian
from .reliability_outcrossing import run_outcrossing
from .reply import render_reply, value_list
from .reliability_groups import Cutsets, correlate_tcl_group, print_reliability
from .system_reliability import run_system_analysis
from frontends.opensees.reply import Reply
from frontends.opensees.session import OpenSeesSession


struct TclReliability:
    var session: Optional[Pointer[OpenSeesSession, MutUntrackedOrigin]]
    var variables: Dict[Int, RandomVariable]
    var transform: ReliabilityTransformation
    var enabled: Bool
    var random_parameters: Dict[Int, Int]
    var evaluator_configured: Bool
    var evaluator_script: String
    var finite_difference: Bool
    var active_expression: String
    var hessian_configured: Bool
    var curvature_fitting: Bool
    var random_generator_configured: Bool
    var form: FormSettings
    var cutsets: Cutsets

    def __init__(out self):
        self.session = None
        self.variables = {}
        self.transform = ReliabilityTransformation()
        self.enabled = False
        self.random_parameters = {}
        self.evaluator_configured = False
        self.evaluator_script = ""
        self.finite_difference = False
        self.active_expression = ""
        self.hessian_configured = False
        self.curvature_fitting = False
        self.random_generator_configured = False
        self.form = FormSettings()
        self.cutsets = Cutsets()

    def update(mut self, interp: Raw, enable: Bool) raises:
        if enable and self.enabled:
            raise Error("reliability domain already exists")
        var commands = rv_commands()
        for command in reliability_definition_commands():
            commands.append(command)
        commands.extend(
            [
                "cutset",
                "getCutsetTags",
                "getCutsetComponents",
                "correlateGroup",
                "correlationStructure",
                "printReliability",
            ]
        )
        commands.append("functionEvaluator")
        commands.append("gradientEvaluator")
        commands.append("runFOSMAnalysis")
        commands.append("runFORMAnalysis")
        commands.append("runSORMAnalysis")
        commands.append("runSystemAnalysis")
        for selector in form_selectors():
            commands.append(selector)
        commands.append("runImportanceSamplingAnalysis")
        commands.extend(["runGFunVizAnalysis", "runMonteCarloResponseAnalysis"])
        commands.extend(["computeHessian", "hessianEvaluator", "runOutCrossingAnalysis"])
        commands.append("startPoint")
        commands.append("randomNumberGenerator")
        commands.append("probabilityTransformation")
        commands.append("transformUtoX")
        commands.extend(["alphaFORM", "betaFORM", "gammaFORM"])
        commands.extend(["getStdNormalPDF", "getStdNormalCDF", "getStdNormalInverseCDF"])
        if enable:
            var context = Raw(unsafe_from_address=Int(Pointer(to=self)))
            for name in commands:
                register(interp, name, rv_callback, context)
        else:
            for item in commands:
                # TclReliabilityBuilder leaves its alphaFORM command registered.
                if item == "alphaFORM":
                    continue
                var name = item.copy()
                _ = external_call["Tcl_DeleteCommand", Int32](interp, name.as_c_string_span().ptr())
            self.variables.clear()
            self.random_parameters.clear()
            self.evaluator_configured = False
            self.evaluator_script = ""
            self.finite_difference = False
            self.active_expression = ""
            self.hessian_configured = False
            self.curvature_fitting = False
            self.random_generator_configured = False
            self.form = FormSettings()
            self.transform = ReliabilityTransformation()
            self.cutsets = Cutsets()
        self.enabled = enable


def rv_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var state = context.unsafe_bitcast[TclReliability]()
    try:
        var name = word(words, 0)
        var command = String(name[byte=2:]) if name.startswith("::") else name^
        var args = TclArgs(interp, words, Int(count))
        if command in ["cutset", "getCutsetTags", "getCutsetComponents"]:
            state[].cutsets.apply(interp, command, args, state[].transform)
            return 0
        if command in ["correlateGroup", "correlationStructure"]:
            correlate_tcl_group(interp, command, args)
            return 0
        if command == "printReliability":
            print_reliability(state[].variables, state[].transform, args.count() > 1)
            result(interp, "")
            return 0
        if command == "runSystemAnalysis":
            expect(state[].evaluator_configured, "system analysis requires a function evaluator")
            run_system_analysis(interp, args, state[].variables, state[].transform, state[].cutsets)
            result(interp, "")
            return 0
        if command in ["runGFunVizAnalysis", "runMonteCarloResponseAnalysis"]:
            var variables = state[].variables.copy()
            var transformation = ReliabilityTransformation()
            transformation.count = state[].transform.count
            transformation.cholesky = state[].transform.cholesky.copy()
            if command == "runMonteCarloResponseAnalysis":
                expect(
                    state[].random_generator_configured,
                    "configure the random number generator first",
                )
                run_monte_carlo_response(interp, args, variables, transformation)
            else:
                expect(state[].evaluator_configured, "configure the function evaluator first")
                run_gfun_visualization(
                    interp,
                    args,
                    variables,
                    transformation,
                    state[].active_expression.copy(),
                    state[].evaluator_script.copy(),
                    state[].form.secant,
                )
            result(interp, "")
            return 0
        if command == "startPoint":
            reliability_start_point(state[].variables, args, False)
            result(interp, "")
            return 0
        if command == "randomNumberGenerator":
            _ = reliability_random_generator(args)
            state[].random_generator_configured = True
            result(interp, "")
            return 0
        if command == "functionEvaluator":
            expect(
                args.count() in [2, 4] and args.token(1) == "Tcl", "expected Tcl function evaluator"
            )
            if args.count() == 4:
                expect(args.token(2) in ["-file", "-command"], "expected -file or -command")
            state[].evaluator_configured = True
            state[].evaluator_script = args.word(3) if args.count() == 4 else ""
            state[].finite_difference = False
            state[].form.implicit_gradient = False
            state[].active_expression = ""
            result(interp, "")
            return 0
        if command == "gradientEvaluator":
            expect(
                state[].evaluator_configured, "configure functionEvaluator before gradientEvaluator"
            )
            expect(args.count() >= 2, "gradientEvaluator requires a type")
            var kind = args.token(1)
            expect(kind in ["FiniteDifference", "Implicit"], "unknown gradient evaluator")
            var i = 2
            while i < args.count():
                var option = args.word(i)
                expect(option in ["-pert", "-check"], "unknown FiniteDifference option")
                if option == "-pert":
                    i += 1
                    expect(i < args.count(), "-pert expects a number")
                    _ = args.number(i)
                i += 1
            state[].form.implicit_gradient = kind == "Implicit"
            state[].finite_difference = not state[].form.implicit_gradient
            result(interp, "")
            return 0
        if command == "hessianEvaluator":
            state[].hessian_configured = False
            expect(
                state[].evaluator_configured, "configure functionEvaluator before hessianEvaluator"
            )
            configure_hessian(args)
            state[].hessian_configured = True
            result(interp, "")
            return 0
        if command == "computeHessian":
            write_standalone_hessian(args, len(state[].variables))
            result(interp, "")
            return 0
        if command == "findCurvatures":
            state[].form.curvature_configured = False
            state[].curvature_fitting = False
            state[].form.search_curvatures = None
            if args.count() == 2 and args.word(1) == "bySearchAlgorithm":
                raise Error("bySearchAlgorithm requires the number of curvatures")
            if args.count() >= 2 and args.word(1) == "curvatureFitting":
                expect(
                    state[].hessian_configured and state[].transform.count >= 0,
                    (
                        "configure Hessian evaluator and probability transformation before"
                        " curvature fitting"
                    ),
                )
                expect(
                    len(state[].form.results) > 0, "run FORM before selecting a curvature algorithm"
                )
                state[].curvature_fitting = True
                result(interp, "")
                return 0
        if command == "runOutCrossingAnalysis":
            expect(
                state[].evaluator_configured and state[].finite_difference,
                "configure function and gradient evaluators before OutCrossing",
            )
            var variables = state[].variables.copy()
            var bindings = state[].random_parameters.copy()
            var transformation = ReliabilityTransformation()
            transformation.count = state[].transform.count
            transformation.cholesky = state[].transform.cholesky.copy()
            transformation.limit_states = state[].transform.limit_states.copy()
            var host = TclFosmHost(interp, state[].evaluator_script, state[].session)
            state[].active_expression = run_outcrossing(
                host, args, variables, bindings, transformation, state[].form
            )
            result(interp, "")
            return 0
        if command in form_selectors():
            state[].form.configure(
                command,
                args,
                state[].evaluator_configured,
                state[].finite_difference or state[].form.implicit_gradient,
            )
            result(interp, "")
            return 0
        if command == "runSORMAnalysis":
            var host = TclFosmHost(interp, state[].evaluator_script, state[].session)
            if state[].curvature_fitting:
                var variables = state[].variables.copy()
                var bindings = state[].random_parameters.copy()
                var transformation = ReliabilityTransformation()
                transformation.cholesky = state[].transform.cholesky.copy()
                transformation.limit_states = state[].transform.limit_states.copy()
                var results = state[].form.results.copy()
                var fitted = fit_curvatures(host, variables, bindings, transformation, results)
                run_sorm(host, args, state[].form, fitted)
            else:
                run_sorm(host, args, state[].form)
            result(interp, "")
            return 0
        if command in ["runFOSMAnalysis", "runImportanceSamplingAnalysis", "runFORMAnalysis"]:
            expect(state[].evaluator_configured, "configure the function evaluator first")
            if command == "runFOSMAnalysis":
                expect(args.count() == 2, "runFOSMAnalysis expects an output file")
                expect(
                    state[].finite_difference or state[].form.implicit_gradient,
                    "FOSM requires a gradient evaluator",
                )
            # Evaluation runs Tcl scripts that may mutate the live interpreter and
            # its OpenSees session. Use a stable snapshot of the analysis inputs.
            var variables = state[].variables.copy()
            var bindings = state[].random_parameters.copy()
            var transformation = ReliabilityTransformation()
            transformation.correlations = state[].transform.correlations.copy()
            transformation.cholesky = state[].transform.cholesky.copy()
            transformation.limit_states = state[].transform.limit_states.copy()
            var host = TclFosmHost(interp, state[].evaluator_script, state[].session)
            var expression: String
            if command == "runFORMAnalysis":
                expression = run_form(host, args, variables, bindings, transformation, state[].form)
            elif command == "runFOSMAnalysis":
                expression = run_fosm(
                    host,
                    args.word(1),
                    variables,
                    bindings,
                    transformation,
                    state[].form.implicit_gradient,
                )
            else:
                expression = save_importance_samples(
                    host, args, variables, bindings, transformation
                )
            state[].active_expression = expression^
            result(interp, "")
            return 0
        if command == "performanceFunction" and state[].evaluator_configured:
            expect(args.count() == 2, "define performance functions before functionEvaluator")
            expect(state[].active_expression != "", "function evaluator has no active expression")
            var value = eval_lsf(interp, state[].active_expression)
            render_reply(interp, Reply(value), "%35.20f", "")
            return 0
        if command in ["alphaFORM", "betaFORM", "gammaFORM"]:
            var scalar = command == "betaFORM"
            expect(args.count() >= (2 if scalar else 3), command + " expects FORM tags")
            expect(state[].evaluator_configured, command + " requires a function evaluator")
            var key = String(args.integer(1))
            if not scalar:
                var tag = args.integer(2)
                expect(tag in state[].variables, "unknown random variable")
                # The reference getter uses the RV index even though FORM publishes by tag.
                key += "," + String(state[].variables[tag].index)
            var value = external_call["Tcl_GetVar2Ex", Raw](
                interp, command.as_c_string_span().ptr(), key.as_c_string_span().ptr(), Int32(0)
            )
            var response = -1.0
            if Int(value) != 0:
                if (
                    external_call["Tcl_GetDoubleFromObj", Int32](
                        interp, value, Pointer(to=response)
                    )
                    != 0
                ):
                    raise Error(result_string(interp))
            render_reply(interp, Reply(response), "%35.20f", "")
            return 0
        if command == "probabilityTransformation":
            state[].transform.configure(args, state[].variables)
            result(interp, "")
            return 0
        if command in ["getStdNormalPDF", "getStdNormalCDF", "getStdNormalInverseCDF"]:
            expect(args.count() >= 2, command + " expects a value")
            var value = args.number(1)
            if command == "getStdNormalPDF":
                value = normal_pdf(1.0, value)
            elif command == "getStdNormalCDF":
                value = _normal_cdf(value)
            else:
                value = _normal_quantile(value)
            render_reply(interp, Reply(value), "%35.20f", "")
            return 0
        if command == "transformUtoX":
            var reply = state[].transform.apply(state[].variables, args, False)
            if reply.value.isa[List[Float64]]():
                ref values = reply.value[List[Float64]]
                var text = value_list(interp, values, 0, len(values), "%f")
                result(interp, text + " " if len(values) else "")
            else:
                render_reply(interp, reply)
            return 0
        if command in reliability_definition_commands():
            var reply = state[].transform.define(command, args)
            render_reply(interp, reply)
            if command == "getLSFTags" and len(reply.value[List[Int]]):
                result(interp, result_string(interp) + " ")
            return 0
        var reply = random_variable_command(
            state[].variables, command, TclArgs(interp, words, Int(count))
        )
        render_reply(interp, reply, "%35.20f", "")
        if command == "getRVTags" and len(reply.value[List[Int]]):
            result(interp, result_string(interp) + " ")
        return 0
    except error:
        result(interp, String(error))
        return 1
