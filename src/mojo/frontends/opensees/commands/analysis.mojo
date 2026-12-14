from solver.run_case.analysis.variable_time_step import VariableTimeStep
from solver.run_case.nonlinear_convergence import convergence_norm_count
from ..reply import Reply
from solver.amd_order import require_amd_library
from ..host import CommandHost
from solver.run_case.analysis.arc_length import ArcLength
from solver.run_case.analysis.eq_path import EQPath
from solver.run_case.analysis.hs_constraint import HSConstraint
from solver.run_case.analysis.min_unbal_disp_norm import MinUnbalDispNorm
from solver.run_case.input_types import (
    AnalysisInput,
    AutoConstraintOptions,
    SolverAttemptInput,
    analysis_algorithm_tag,
    hht_generalized_explicit_coefficients,
    integrator_type_tag,
    nonlinear_test_type_tag,
)
from solver.run_case.nonlinear_line_search import LineSearchKind
from solver.run_case.nonlinear_acceleration import HallMethod, NewtonTangent
from tag_types import AnalysisAlgorithmTag, ConstraintHandlerTag, IntegratorTypeTag
from std.math import isfinite
from engine_api.case_builder import CaseBuilder
from engine_api.builder.patterns import apply_element_load_queries, freeze_element_load_queries
from engine_api.builder.modal import set_modal_damping, solve_eigen
from solver.run_case.input_types import canonical_analysis_system_name, constraint_handler_tag
from solver.run_case.nonlinear_convergence import ConvergenceTestOptions
from ..args import CommandArgs, expect, require, optional_integer, optional_number
from engine_api.builder.analysis import (
    analyze,
    load_const,
    set_system,
    set_initial_state,
    set_time,
    wipe_analysis,
)


def read_analyze_time[
    A: CommandArgs
](s: CaseBuilder, args: A) raises -> Tuple[Optional[Float64], Optional[VariableTimeStep]]:
    var n = args.count()
    if n == 3 and s.analysis_state.transient_analysis:
        # Live loops run `analyze 1 $dt` every step. Read the step before any
        # string form of `$dt`: only a step that is not a number can be the
        # trailing -noFlush, which leaves no step.
        try:
            return (Optional(args.number(2)), None)
        except error:
            if args.token(2) == "-noFlush":
                require(False, "analyze expects steps, timestep and optional adaptive bounds")
            raise error^
    if n > 2 and args.token(n - 1) == "-noFlush":
        n -= 1
    if not s.analysis_state.transient_analysis:
        require(n == 2, "analyze argument form")
        return (None, None)
    require(n in [3, 6], "analyze expects steps, timestep and optional adaptive bounds")
    var dt = args.number(2)
    if n == 3:
        return (Optional(dt), None)
    expect(
        s.analysis_state.variable_transient_analysis,
        "analyze requires a variable transient analysis for adaptive bounds",
    )
    var minimum = args.number(3)
    var maximum = args.number(4)
    var desired_iterations = args.integer(5)
    expect(
        isfinite(minimum)
        and isfinite(maximum)
        and minimum > 0.0
        and minimum <= maximum
        and desired_iterations > 0,
        "invalid adaptive timestep bounds or iteration target",
    )
    return (Optional(dt), Optional(VariableTimeStep(minimum, maximum, desired_iterations)))


def handle[
    A: CommandArgs, H: CommandHost
](mut s: CaseBuilder, command: String, args: A, host: H) raises -> Reply:
    var n = args.count()
    if command == "system":
        expect(n >= 2, "system expects a solver name")
        var name = args.word(1)
        require(
            name
            in [
                "BandGeneral",
                "BandGEN",
                "BandGen",
                "BandSPD",
                "ProfileSPD",
                "SProfileSPD",
                "SuperLU",
                "SparseGeneral",
                "SparseGEN",
                "Mumps",
                "UmfPack",
                "Umfpack",
                "FullGeneral",
                "SparseSYM",
                "SparseSPD",
                "Diagonal",
                "MPIDiagonal",
            ],
            "system solver " + name,
        )
        var lumped_option = (
            name in ["Diagonal", "MPIDiagonal"] and n > 2 and args.token(2) in ["lumped", "-lumped"]
        )
        var use_lumping = lumped_option and name == "Diagonal" and host.python_semantics()
        if name == "MPIDiagonal" and not host.python_semantics():
            name = "Diagonal"
        var kind = canonical_analysis_system_name(name)
        var options: List[String] = []
        if use_lumping:
            options.append("lumped")
        elif not lumped_option:
            for i in range(2, n):
                options.append(args.token(i))
        if kind == "SuperLU" and host.python_semantics():
            # Tcl commands.cpp starts SuperLU with natural columns. The
            # Python factory defaults to minimum degree on A^T A.
            if "-permSpec" not in options and "permSpec" not in options:
                options.append("-permSpec")
                options.append("1")
        set_system(s, kind, options^)
    elif command == "numberer":
        expect(n >= 2, "numberer expects a type")
        var kind = args.word(1)
        if kind in ["ParallelPlain", "ParallelRCM"]:
            require(host.python_semantics(), "parallel numberer requires OpenSeesPy")
        else:
            require(kind in ["RCM", "Plain", "AMD"], "numberer " + kind)
        if kind == "AMD":
            require_amd_library()
        if host.python_semantics():
            s.analysis_state.numberer = kind^
            s.analysis_state.modified_newton_system_resized = True
        elif s.analysis_state.static_analysis or s.analysis_state.transient_analysis:
            # Tcl's specifyNumberer keeps the active analysis bound to its
            # original numberer until the analysis object is replaced.
            s.analysis_state.pending_tcl_numberer = kind^
        else:
            s.analysis_state.numberer = kind^
    elif command == "constraints":
        expect(n >= 2, "constraints expects a handler")
        var kind = args.word(1)
        var retain_handler = s.analysis_state.tcl_static_analysis
        var current_kind = s.input.analysis.constraints
        var current_tag = s.input.analysis.constraints_tag
        var current_auto = s.input.analysis.auto_constraints
        var current_lagrange_sp = s.input.analysis.lagrange_sp
        var current_lagrange_mp = s.input.analysis.lagrange_mp
        var current_penalty_sp = s.analysis_state.penalty_sp
        var current_penalty_mp = s.analysis_state.penalty_mp
        if kind == "Penalty":
            expect(n >= 4, "constraints Penalty expects SP and MP coefficients")
            require(n == 4, "constraints Penalty trailing options")
            var sp = args.number(2)
            var mp = args.number(3)
            require(
                isfinite(sp) and isfinite(mp) and sp > 0 and mp > 0,
                "Penalty coefficients must be positive",
            )
            s.analysis_state.penalty_sp = sp
            s.analysis_state.penalty_mp = mp
        elif kind == "Auto":
            var options = AutoConstraintOptions(None, 3.0, False)
            var auto = False
            var i = 2
            while i < n:
                var option = args.word(i)
                i += 1
                if option in ["-verbose", "-Verbose"]:
                    options.verbose = True
                elif option in ["-autoPenalty", "-AutoPenalty"]:
                    expect(not options.user_penalty and i < n, "invalid Auto penalty options")
                    options.orders_of_magnitude = args.number(i)
                    auto = True
                    i += 1
                elif option in ["-userPenalty", "-UserPenalty"]:
                    expect(not auto and i < n, "invalid Auto penalty options")
                    options.user_penalty = args.number(i)
                    i += 1
            if (
                not retain_handler
                and s.input.analysis.constraints_tag == ConstraintHandlerTag.Auto
                and (s.analysis_state.static_analysis or s.analysis_state.transient_analysis)
            ):
                return Reply()
            s.input.analysis.auto_constraints = options
        elif kind == "Lagrange":
            require(n in [2, 3, 4], "constraints Lagrange coefficient form")
            var sp = args.number(2) if n == 4 or (n == 3 and host.python_semantics()) else 1.0
            var mp = args.number(3) if n == 4 else 1.0
            expect(isfinite(sp) and isfinite(mp), "Lagrange coefficients must be finite")
            if (
                not retain_handler
                and s.input.analysis.constraints_tag == ConstraintHandlerTag.Lagrange
                and (s.analysis_state.static_analysis or s.analysis_state.transient_analysis)
            ):
                return Reply()
            s.input.analysis.lagrange_sp = sp
            s.input.analysis.lagrange_mp = mp
        else:
            require(
                kind == "Transformation" or (n == 2 and kind == "Plain"),
                "constraints " + kind,
            )
        var kind_tag = constraint_handler_tag(kind)
        if retain_handler:
            # Tcl replaces its builder's handler, but StaticAnalysis retains
            # the original handler until the analysis object is replaced.
            var sp = (
                s.analysis_state.penalty_sp if kind == "Penalty" else s.input.analysis.lagrange_sp
            )
            var mp = (
                s.analysis_state.penalty_mp if kind == "Penalty" else s.input.analysis.lagrange_mp
            )
            s.analysis_state.pending_tcl_handler = (
                kind,
                kind_tag,
                sp,
                mp,
                s.input.analysis.auto_constraints,
            )
            s.input.analysis.constraints = current_kind
            s.input.analysis.constraints_tag = current_tag
            s.input.analysis.auto_constraints = current_auto
            s.input.analysis.lagrange_sp = current_lagrange_sp
            s.input.analysis.lagrange_mp = current_lagrange_mp
            s.analysis_state.penalty_sp = current_penalty_sp
            s.analysis_state.penalty_mp = current_penalty_mp
            return Reply()
        s.analysis_state.has_constraints = True
        s.input.analysis.constraints = kind
        s.input.analysis.constraints_tag = kind_tag
    elif command == "algorithm":
        if n >= 2 and args.token(1) == "MillerNewton":
            expect(s.analysis_state.has_test, "MillerNewton requires a convergence test")
        s.analysis_state.algorithm = read_algorithm(n, args)
        s.analysis_state.modified_newton_has_run = False
        s.analysis_state.linear_algorithm = args.word(1) == "Linear"
    elif command == "analysis":
        expect(n >= 2, "analysis expects a type")
        var kind = args.word(1)
        var variable = kind in [
            "VariableTransient",
            "VariableTimeStepTransient",
            "TransientWithVariableTimeStep",
        ]
        require(
            n == 2 or (variable and n == 3 and args.token(2) == "-noWarnings"), "analysis options"
        )
        require(variable or kind in ["Static", "Transient"], "analysis " + kind)
        if s.analysis_state.tcl_static_analysis:
            if kind == "Static":
                return Reply()
            if s.analysis_state.pending_tcl_handler:
                var (handler, tag, sp, mp, options) = s.analysis_state.pending_tcl_handler.value()
                s.analysis_state.has_constraints = True
                s.input.analysis.constraints = handler
                s.input.analysis.constraints_tag = tag
                s.input.analysis.auto_constraints = options
                if tag == ConstraintHandlerTag.Penalty:
                    s.analysis_state.penalty_sp = sp
                    s.analysis_state.penalty_mp = mp
                elif tag == ConstraintHandlerTag.Lagrange:
                    s.input.analysis.lagrange_sp = sp
                    s.input.analysis.lagrange_mp = mp
                s.analysis_state.pending_tcl_handler = None
        if kind == "Transient" and s.analysis_state.variable_transient_analysis:
            return Reply()
        # A new analysis object resizes the SOE before its first step. Tcl keeps
        # an analysis of the same kind, while OpenSeesPy always replaces it.
        var next_analysis_object = (
            host.python_semantics()
            or (kind == "Static") != s.analysis_state.static_analysis
            or variable != s.analysis_state.variable_transient_analysis
        )
        if next_analysis_object:
            s.analysis_state.modified_newton_system_resized = True
            s.analysis_state.transient_handler_initialized = False
            s.patterns_state.first_late_imposed_motion = None
            if s.analysis_state.pending_tcl_numberer:
                s.analysis_state.numberer = s.analysis_state.pending_tcl_numberer.value().copy()
                s.analysis_state.pending_tcl_numberer = None
        s.analysis_state.preserve_newmark_on_initial_state_reset = False
        s.analysis_state.static_analysis = kind == "Static"
        s.analysis_state.tcl_static_analysis = kind == "Static" and not host.python_semantics()
        s.input.analysis.tcl_static_plain_handler = (
            s.analysis_state.tcl_static_analysis
            and s.input.analysis.constraints_tag == ConstraintHandlerTag.Plain
        )
        s.analysis_state.transient_analysis = kind == "Transient" or variable
        s.analysis_state.variable_transient_analysis = variable
        s.analysis_state.eigen_initialized_transient = False
        if variable or kind == "Static":
            if s.analysis_state.algorithm.algorithm == "":
                s.analysis_state.algorithm.algorithm = "Newton"
                s.analysis_state.algorithm.algorithm_tag = AnalysisAlgorithmTag.Newton
            var static = kind == "Static"
            if not s.analysis_state.integrator or static != s.analysis_state.static_integrator:
                var integrator = AnalysisInput()
                if static:
                    integrator.integrator_type = "LoadControl"
                    integrator.integrator_tag = IntegratorTypeTag.LoadControl
                    integrator.integrator_step = 1.0
                    integrator.integrator_min_step = 1.0
                    integrator.integrator_max_step = 1.0
                    integrator.has_integrator_step = True
                else:
                    integrator.integrator_type = "Newmark"
                    integrator.integrator_tag = IntegratorTypeTag.Newmark
                s.analysis_state.integrator = integrator
                s.analysis_state.static_integrator = static
            if s.analysis_state.numberer == "":
                s.analysis_state.numberer = "RCM"
            if not s.analysis_state.has_system:
                set_system(s, "ProfileSPD", [])
    elif command == "test":
        var (kind, tolerance, max_iterations, options) = read_test(n, args)
        s.analysis_state.has_test = True
        s.analysis_state.test_type = kind
        s.analysis_state.test_options = options
        s.analysis_state.tolerance = tolerance
        s.analysis_state.max_iterations = max_iterations
    elif command == "integrator":
        expect(n >= 2, "integrator type is required")
        var kind = args.word(1)
        if kind == "ParallelDisplacementControl":
            require(host.python_semantics(), "ParallelDisplacementControl requires OpenSeesPy")
            expect(
                n in [5, 8],
                (
                    "ParallelDisplacementControl expects node, DOF, increment and optional adaptive"
                    " bounds"
                ),
            )
            kind = "DisplacementControl"
        if kind in ["HarmonicSteadyState", "HarmonicSS"]:
            require(host.python_semantics(), "HarmonicSteadyState requires OpenSeesPy")
            kind = "HarmonicSteadyState"
        var static = kind in [
            "LoadControl",
            "DisplacementControl",
            "ArcLength",
            "ArcLength1",
            "EQPath",
            "MinUnbalDispNorm",
            "HSConstraint",
            "HarmonicSteadyState",
        ]
        if static:
            s.analysis_state.integrator = _static_integrator(n, args, kind)
        else:
            s.analysis_state.integrator = _transient_integrator(n, args, kind)
            if kind == "Newmark":
                s.analysis_state.eigen_initialized_transient = False
                if not s.analysis_state.transient_handler_initialized:
                    s.patterns_state.first_late_imposed_motion = None
        s.analysis_state.preserve_newmark_on_initial_state_reset = False
        s.analysis_state.static_integrator = static
        s.analysis_state.load_control_has_run = False
        s.analysis_state.static_path_has_run = False
    elif command == "wipeAnalysis":
        require(n == 1, "wipeAnalysis options")
        wipe_analysis(s)
    elif command == "setCreep":
        expect(n >= 2, "setCreep expects an integer flag")
        s.analysis_state.creep_enabled = args.integer(1) == 1
    elif command == "setTime":
        expect(n >= 2, "setTime expects one value")
        require(n == 2, "setTime trailing options")
        set_time(s, args.number(1))
    elif command == "InitialStateAnalysis":
        require(n == 2 and args.word(1) in ["on", "off"], "InitialStateAnalysis form")
        set_initial_state(s, args.word(1) == "on")
    elif command == "initialize":
        require(n == 1, "initialize options")
        s.analysis_state.pending_initialize = True
        if s.analysis_state.transient_analysis:
            s.analysis_state.transient_handler_initialized = True
    elif command == "loadConst":
        require(n == 1 or (n == 3 and args.word(1) == "-time"), "loadConst arguments")
        load_const(s, args.number(2) if n == 3 else s.analysis_state.current_time)
        freeze_element_load_queries(s)
    elif command == "eigen":
        expect(n >= 2, "eigen requires a mode count")
        var modes = args.integer(n - 1)
        require(modes > 0, "eigen with a nonpositive mode count")
        var standard = False
        var largest = False
        var lapack = False
        var full_gen_lapack = False
        for i in range(1, n - 1):
            var flag = args.word(i).lower()
            while flag.startswith("-"):
                var stripped = String(flag[byte=1:])
                flag = stripped^
            if flag in ["standard", "frequency", "generalized"]:
                standard = flag == "standard"
            elif flag == "findlargest":
                largest = True
            elif flag in ["fullgenlapack", "fullgenlapackeigen"]:
                lapack = True
                full_gen_lapack = True
            elif flag in ["symmbandlapack", "symmbandlapackeigen"]:
                lapack = True
                full_gen_lapack = False
            elif flag in ["genbandarpack", "genbandarpackeigen"]:
                lapack = False
                full_gen_lapack = False
        var values = solve_eigen(
            s, modes, standard, largest and not lapack, not lapack, full_gen_lapack
        )
        return Reply(values^)
    elif command in ["modalDamping", "modalDampingQ"]:
        expect(n >= 2, command + " expects damping ratios")
        expect(
            s.analysis_state.eigen_modes > 0 or not host.python_semantics(),
            command + " requires eigen",
        )
        var ratios: List[Float64] = []
        for i in range(1, n):
            ratios.append(args.number(i))
        set_modal_damping(s, ratios^, command == "modalDamping")
    elif command == "analyze":
        if s.analysis_state.eigen_initialized_transient and not s.analysis_state.transient_analysis:
            require(n == 3, "analyze arguments after eigen")
            s.analysis_state.transient_analysis = True
            if not s.analysis_state.integrator:
                var integrator = AnalysisInput()
                integrator.integrator_type = "Newmark"
                integrator.integrator_tag = integrator_type_tag("Newmark")
                integrator.integrator_gamma = 0.5
                integrator.integrator_beta = 0.25
                s.analysis_state.integrator = integrator
            if not s.analysis_state.has_constraints:
                s.input.analysis.constraints = "Transformation"
                s.input.analysis.constraints_tag = constraint_handler_tag("Transformation")
            if s.analysis_state.numberer == "":
                s.analysis_state.numberer = "RCM"
            if not s.analysis_state.has_system:
                set_system(s, "ProfileSPD", [])

        expect(
            s.analysis_state.static_analysis or s.analysis_state.transient_analysis,
            "analysis type must be set before analyze",
        )
        var (dt, variable_step) = read_analyze_time(s, args)
        var steps = args.integer(1)
        if variable_step and Float64(steps) * dt.value() <= 0.0:
            return Reply(0)
        var options = host.batch_step_options(s, steps)
        analyze(
            s,
            steps,
            dt,
            options.attempts,
            options.continuation,
            options.displacement_limit,
            variable_step,
        )
        apply_element_load_queries(s, s.analysis_state.current_time)
        return Reply(0)
    elif command == "nodeDisp":
        expect(n >= 2 and s.dimension > 0, "nodeDisp expects a node id")
        var node = args.integer(1)
        if n >= 3:
            var dof = args.integer(2)
            return Reply(s.analysis_state.displacements.get((node, dof), 0.0))
        else:
            var values: List[Float64] = []
            for i in range(s.dofs):
                values.append(s.analysis_state.displacements.get((node, i + 1), 0.0))
            return Reply(values^)
    return Reply()


def read_test[
    A: CommandArgs
](n: Int, args: A) raises -> Tuple[String, Float64, Int, ConvergenceTestOptions]:
    expect(n >= 2, "test type is required")
    var kind = args.word(1)
    var combined = kind in ["NormDispAndUnbalance", "NormDispOrUnbalance"]
    var absolute = kind in ["NormUnbalance", "NormDispIncr", "EnergyIncr"]
    var fixed = kind == "FixedNumIter"
    require(
        combined
        or absolute
        or fixed
        or kind
        in [
            "RelativeNormDispIncr",
            "RelativeNormUnbalance",
            "RelativeEnergyIncr",
            "RelativeTotalNormDispIncr",
        ],
        "test " + kind,
    )
    var end = 5 if combined else (3 if fixed else 4)
    require(end <= n <= end + 3, "test " + kind + " argument form")
    var tolerance = 0.0 if fixed else args.number(2)
    var max_iterations = args.integer(end - 1)
    require(
        max_iterations > 0 and (fixed or tolerance != 0.0),
        "test " + kind + " requires positive maxIters and nonzero tolerance",
    )
    var options = ConvergenceTestOptions(
        optional_integer(args, n, end + 1, 2),
        optional_integer(args, n, end, 0),
    )
    if combined:
        options.unbalance_tol = args.number(3)
        options.max_incr = optional_integer(args, n, end + 2, -1)
    elif n == end + 3:
        var max_tol = args.number(end + 2)
        if absolute:
            options.max_tol = max_tol
    return (kind, tolerance, max_iterations, options)


def read_algorithm[A: CommandArgs](n: Int, args: A) raises -> SolverAttemptInput:
    expect(n >= 2, "algorithm expects a name")
    var kind = args.word(1)
    var attempt = SolverAttemptInput()
    if kind in ["NewtonHall", "NewtonHallM"]:
        attempt.algorithm = "NewtonHallM"
        attempt.algorithm_tag = AnalysisAlgorithmTag.NewtonHallM
        expect(n >= 3, "NewtonHallM requires an initial factor")
        attempt.acceleration.initial_weight = args.number(2)
        attempt.acceleration.hall_method = HallMethod.Exponential
        var c = 100.0
        var i = 3
        while i < n:
            var method = args.word(i).lower()
            expect(i + 1 < n, "NewtonHallM method requires a value")
            var value = args.number(i + 1)
            i += 2
            if method == "-exp":
                attempt.acceleration.hall_alpha = value
            elif method == "-sigmoid":
                expect(i < n, "NewtonHallM sigmoid requires a midpoint")
                attempt.acceleration.hall_method = HallMethod.Sigmoid
                attempt.acceleration.hall_alpha = value
                c = args.number(i)
                i += 1
            elif method == "-constant":
                attempt.acceleration.hall_method = HallMethod.Constant
                c = value
            else:
                require(False, "algorithm NewtonHallM option " + method)
        if attempt.acceleration.hall_method == HallMethod.Sigmoid:
            attempt.acceleration.hall_midpoint = c
        elif attempt.acceleration.hall_method == HallMethod.Constant:
            attempt.acceleration.current_weight = c
        return attempt
    if kind == "ExpressNewton":
        attempt.algorithm = kind
        attempt.algorithm_tag = AnalysisAlgorithmTag.ExpressNewton
        attempt.acceleration.fixed_iterations = max(0, optional_integer(args, n, 2, 2))
        var multiplier = optional_number(args, n, 3, 1.0)
        var initial = False
        for i in range(4, n):
            var option = args.word(i)
            if option in ["-initialTangent", "-InitialTangent"]:
                initial = True
            elif option in ["-currentTangent", "-CurrentTangent"]:
                initial = False
            else:
                require(option in ["-factorOnce", "-FactorOnce"], "ExpressNewton option " + option)
                attempt.acceleration.factor_once = True
        if initial:
            attempt.acceleration.initial_weight = multiplier
            attempt.acceleration.current_weight = 0.0
        else:
            attempt.acceleration.current_weight = multiplier
        return attempt
    if kind == "MillerNewton":
        attempt.algorithm = kind
        attempt.algorithm_tag = AnalysisAlgorithmTag.MillerNewton
        attempt.acceleration.iterate = NewtonTangent.NoTangent
        var i = 2
        while i < n:
            var option = args.word(i)
            i += 1
            require(i < n, kind + " option " + option)
            if option == "-increment":
                var tangent = args.word(i)
                require(
                    tangent in ["current", "initial"], "MillerNewton increment tangent " + tangent
                )
                attempt.acceleration.increment = (
                    NewtonTangent.Initial if tangent == "initial" else NewtonTangent.Current
                )
            elif option == "-iterate":
                _ = args.word(i)
            elif option == "-maxDim":
                _ = args.integer(i)
            else:
                require(False, kind + " option " + option)
            i += 1
        return attempt
    if kind in ["SecantNewton", "RaphsonNewton", "PeriodicNewton"]:
        attempt.algorithm = kind
        attempt.algorithm_tag = analysis_algorithm_tag(kind)
        var i = 2
        while i < n:
            var option = args.word(i)
            i += 1
            if kind == "SecantNewton" and option == "-initial":
                continue
            require(i < n, kind + " option " + option)
            if option in ["-iterate", "-increment"]:
                var value = args.word(i)
                require(value in ["current", "initial", "noTangent"], kind + " tangent " + value)
                var tangent = NewtonTangent.Current
                if value == "initial":
                    tangent = NewtonTangent.Initial
                elif value == "noTangent":
                    tangent = NewtonTangent.NoTangent
                if option == "-iterate":
                    attempt.acceleration.iterate = tangent
                else:
                    attempt.acceleration.increment = tangent
            elif option == "-maxDim" and kind != "RaphsonNewton":
                attempt.acceleration.max_dim = args.integer(i)
                attempt.krylov_max_dim = attempt.acceleration.max_dim
            elif option == "-numTerms" and kind == "SecantNewton":
                attempt.acceleration.terms = args.integer(i)
            elif option in ["-cutOut", "-cutout"] and kind == "SecantNewton":
                require(i + 1 < n, kind + " " + option + " expects R1 and R2")
                attempt.acceleration.cut_out = True
                attempt.acceleration.r1 = args.number(i)
                attempt.acceleration.r2 = args.number(i + 1)
                i += 1
            else:
                require(False, "algorithm " + kind + " option " + option)
            i += 1
        return attempt
    if kind == "Broyden":
        attempt.algorithm = kind
        attempt.algorithm_tag = AnalysisAlgorithmTag.Broyden
        for i in range(2, n - 1):
            if args.token(i) == "-count":
                attempt.broyden_count = Int(args.number(i + 1))
                break
        return attempt
    if kind == "Linear":
        require(n == 2, "algorithm Linear options")
        kind = "Newton"
    elif kind == "ModifiedNewton":
        # OPS_ModifiedNewton interprets the first option only. Hall consumes
        # coefficients only when exactly two arguments follow it.
        attempt.algorithm_tag = AnalysisAlgorithmTag.ModifiedNewton
        if n > 2:
            var option = args.word(2)
            if option in ["-factoronce", "-FactorOnce"]:
                attempt.acceleration.factor_once = True
            elif option == "-initial":
                kind = "ModifiedNewtonInitial"
                attempt.algorithm_tag = AnalysisAlgorithmTag.ModifiedNewtonInitial
            elif option == "-secant":
                attempt.algorithm_tag = AnalysisAlgorithmTag.ModifiedNewtonSecant
            elif option in ["-hall", "-Hall"]:
                attempt.algorithm_tag = AnalysisAlgorithmTag.ModifiedNewtonHall
                attempt.acceleration.initial_weight = args.number(3) if n == 5 else 0.1
                attempt.acceleration.current_weight = args.number(4) if n == 5 else 0.9
        attempt.algorithm = kind
        return attempt
    elif kind == "Newton":
        # OPS_NewtonRaphsonAlgorithm scans all words and ignores unknown
        # arguments, including the numeric retry arguments in dispControl.tcl.
        for j in range(2, n):
            var flag = args.token(j)
            if flag in ["-initial", "-Initial"]:
                kind = "ModifiedNewtonInitial"
            elif flag in [
                "-secant",
                "-Secant",
                "-hall",
                "-Hall",
                "-intialThenCurrent",
                "-intialCurrent",
            ]:
                require(False, "algorithm Newton option " + flag)
        attempt.algorithm = kind
        attempt.algorithm_tag = analysis_algorithm_tag(kind)
        return attempt
    elif kind == "BFGS":
        attempt.broyden_count = -1
    else:
        require(kind in ["KrylovNewton", "NewtonLineSearch"], "algorithm " + kind)
    attempt.algorithm = kind
    attempt.algorithm_tag = analysis_algorithm_tag(kind)
    if kind == "NewtonLineSearch" and n == 3 and not args.token(2).startswith("-"):
        var alpha = args.number(2)
        if alpha > 0.0:
            attempt.line_search.tol = alpha
        return attempt
    var i = 2
    while i < n:
        var option = args.word(i)
        i += 1
        if kind == "ModifiedNewtonInitial":
            break
        if kind == "BFGS" and option in ["-initial", "-secant"]:
            attempt.algorithm_tag = (
                AnalysisAlgorithmTag.BFGSInitial if option
                == "-initial" else AnalysisAlgorithmTag.BFGSSecant
            )
            continue
        require(i < n, "algorithm " + kind + " option " + option)
        if kind == "BFGS" and option == "-count":
            attempt.broyden_count = args.integer(i)
        elif kind == "KrylovNewton" and option == "-maxDim":
            attempt.krylov_max_dim = Int(args.number(i))
        elif kind == "NewtonLineSearch":
            if option == "-type":
                var search = args.word(i)
                if search == "Bisection":
                    attempt.line_search.kind = LineSearchKind.Bisection
                elif search == "Secant":
                    attempt.line_search.kind = LineSearchKind.Secant
                elif search in ["RegulaFalsi", "LinearInterpolated"]:
                    attempt.line_search.kind = LineSearchKind.RegulaFalsi
                else:
                    require(search == "InitialInterpolated", "NewtonLineSearch type " + search)
                    attempt.line_search.kind = LineSearchKind.InitialInterpolated
            elif option == "-tol":
                attempt.line_search.tol = args.number(i)
            elif option == "-maxIter":
                attempt.line_search.max_iters = args.integer(i)
            elif option == "-minEta":
                attempt.line_search.min_eta = args.number(i)
            elif option == "-maxEta":
                attempt.line_search.max_eta = args.number(i)
            elif option == "-pFlag":
                attempt.line_search.print_flag = args.integer(i)
            else:
                require(False, "NewtonLineSearch option " + option)
        else:
            require(False, "algorithm " + kind + " option " + option)
        i += 1
    return attempt


def _transient_integrator[A: CommandArgs](n: Int, args: A, kind: String) raises -> AnalysisInput:
    var input = AnalysisInput()
    input.integrator_type = kind
    input.integrator_tag = integrator_type_tag(kind)
    var end = n
    if (
        kind
        in [
            "HHTExplicit",
            "KRAlphaExplicit",
            "AlphaOS",
            "AlphaOSGeneralized",
            "AlphaOS_TP",
            "AlphaOSGeneralized_TP",
        ]
        and n > 2
        and args.token(n - 1) == "-updateElemDisp"
    ):
        input.integrator_update_element_disp = True
        end -= 1
    if input.integrator_tag == IntegratorTypeTag.GimmeMCK:
        require(
            n >= 5, "GimmeMCK expects mass, damping, current and optional initial stiffness weights"
        )
        input.integrator_alpha_m = args.number(2)
        input.integrator_alpha_f = args.number(3)
        input.integrator_step = args.number(4)
        input.integrator_theta = args.number(5) if n > 5 else 0.0
    elif kind == "Newmark":
        require(n == 4 or (n == 6 and args.word(4) == "-form"), "Newmark integrator form")
        input.integrator_gamma = args.number(2)
        input.integrator_beta = args.number(3)
        if n == 6:
            var form = args.word(5).upper()
            require(form.byte_length() > 0, "Newmark integration form")
            input.integrator_form = String(form[byte=0:1])
            require(input.integrator_form in ["D", "V", "A"], "Newmark integration form " + form)
    elif kind in ["HHT", "HHT_TP", "GeneralizedAlpha", "AlphaOS", "AlphaOS_TP"]:
        var alpha_count = 2 if kind == "GeneralizedAlpha" else 1
        require(end in [2 + alpha_count, 4 + alpha_count], kind + " integrator form")
        input.integrator_alpha_f = args.number(2 + alpha_count - 1)
        if alpha_count == 2:
            input.integrator_alpha_m = args.number(2)
        var difference = input.integrator_alpha_m - input.integrator_alpha_f
        var base = 1.0 + difference
        input.integrator_gamma = 0.5 + difference
        input.integrator_beta = 0.25 * base * base
        if kind == "HHT_TP" and end == 5:
            input.integrator_beta = args.number(3)
            input.integrator_gamma = args.number(4)
        elif end == 4 + alpha_count:
            input.integrator_gamma = args.number(end - (2 if kind == "HHT" else 1))
            input.integrator_beta = args.number(end - (1 if kind == "HHT" else 2))
    elif kind in [
        "KRAlphaExplicit",
        "AlphaOSGeneralized",
        "AlphaOSGeneralized_TP",
        "HHTGeneralized",
        "HHTGeneralized_TP",
    ]:
        if kind != "KRAlphaExplicit" and end == 6:
            input.integrator_alpha_m = args.number(2)
            input.integrator_alpha_f = args.number(3)
            input.integrator_beta = args.number(4)
            input.integrator_gamma = args.number(5)
        else:
            require(end == 3, kind + " integrator form")
            var rho = args.number(2)
            expect(rho != -1.0, kind + " rho_inf must differ from -1")
            input.integrator_alpha_m = (2.0 - rho) / (1.0 + rho)
            input.integrator_alpha_f = 1.0 / (1.0 + rho)
            input.integrator_gamma = 0.5 * (3.0 - rho) / (1.0 + rho)
            input.integrator_beta = 1.0 / (1.0 + rho) / (1.0 + rho)
    elif kind in ["HHTGeneralizedExplicit", "HHTGeneralizedExplicit_TP"]:
        if kind == "HHTGeneralizedExplicit" and n in [5, 7]:
            input.integrator_update_element_disp = args.word(n - 1) == "-updateElemDisp"
            end -= 1
        require(end in [4, 6], kind + " integrator form")
        input.integrator_alpha_f = args.number(3)
        if end == 4:
            var alpha_i, beta, gamma = hht_generalized_explicit_coefficients(
                args.number(2), input.integrator_alpha_f
            )
            input.integrator_alpha_m = alpha_i
            input.integrator_beta = beta
            input.integrator_gamma = gamma
        else:
            input.integrator_alpha_m = args.number(2)
            input.integrator_beta = args.number(4)
            input.integrator_gamma = args.number(5)
    elif kind == "HHTExplicit":
        require(end in [3, 4], kind + " integrator form")
        input.integrator_alpha_f = args.number(2)
        input.integrator_gamma = optional_number(args, end, 3, 0.5)
    elif kind == "NewmarkExplicit":
        require(n == 3, kind + " integrator form")
        input.integrator_gamma = args.number(2)
    elif kind == "BackwardEuler":
        require(n in [2, 3], kind + " integrator form")
        input.integrator_euler_option = optional_integer(args, n, 2, 0)
    elif kind == "WilsonTheta":
        require(n == 3, kind + " integrator form")
        input.integrator_theta = args.number(2)
    elif kind == "Collocation":
        require(n in [3, 5], kind + " integrator form")
        var theta = args.number(2)
        input.integrator_theta = theta
        if n == 5:
            input.integrator_beta = args.number(3)
            input.integrator_gamma = args.number(4)
        else:
            input.integrator_beta = (
                -6.018722044382699e2 * theta**9.0
                + 6.618777151634235e3 * theta**8.0
                - 3.231561059595987e4 * theta**7.0
                + 9.195359004558867e4 * theta**6.0
                - 1.680788908312227e5 * theta**5.0
                + 2.047005794710718e5 * theta**4.0
                - 1.661421563528177e5 * theta**3.0
                + 8.667950092619179e4 * theta**2.0
                - 2.638652989051994e4 * theta
                + 3.572862280471971e3
            )
    else:
        require(
            n == 2
            and kind
            in [
                "TRBDF2",
                "TRBDF3",
                "PFEM",
                "Bathe",
                "Bathe3",
                "Houbolt",
                "CentralDifference",
                "CentralDifferenceAlternative",
                "CentralDifferenceNoDamping",
                "ExplicitDifference",
                "Explicitdifference",
            ],
            "integrator " + kind,
        )
    return input^


def _static_integrator[A: CommandArgs](n: Int, args: A, kind: String) raises -> AnalysisInput:
    var input = AnalysisInput()
    input.integrator_type = kind
    input.integrator_tag = integrator_type_tag(kind)
    if kind == "HarmonicSteadyState":
        require(n in [4, 7], "HarmonicSteadyState integrator form")
        input.integrator_tag = IntegratorTypeTag.LoadControl
        input.integrator_step = args.number(2)
        input.integrator_theta = args.number(3)
        expect(
            isfinite(input.integrator_step)
            and isfinite(input.integrator_theta)
            and input.integrator_theta != 0.0,
            "HarmonicSteadyState requires a finite increment and nonzero period",
        )
        input.has_integrator_step = True
        input.integrator_min_step = input.integrator_step
        input.integrator_max_step = input.integrator_step
        if n == 7:
            input.integrator_num_iter = args.integer(4)
            input.has_integrator_num_iter = True
            input.integrator_min_step = args.number(5)
            input.integrator_max_step = args.number(6)
            input.has_integrator_min_step = True
            input.has_integrator_max_step = True
    elif kind in ["LoadControl", "MinUnbalDispNorm"]:
        var determinant = (
            kind == "MinUnbalDispNorm" and n >= 4 and args.token(n - 1) in ["-det", "-determinant"]
        )
        var end = n - Int(determinant)
        if kind == "LoadControl":
            expect(end >= 3, "LoadControl requires a load increment")
            for i in range(3, end):
                var option = args.token(i)
                if option.startswith("-") and option.byte_length() > 1:
                    var letter = Int(option.as_bytes()[1])
                    require(
                        not (65 <= letter <= 90 or 97 <= letter <= 122),
                        "LoadControl option " + option,
                    )
        else:
            require(end == 6 or (end == 3 and not determinant), kind + " integrator form")
        input.integrator_step = args.number(2)
        expect(isfinite(input.integrator_step), kind + " requires a finite step")
        input.has_integrator_step = True
        input.integrator_min_step = input.integrator_step
        input.integrator_max_step = input.integrator_step
        if end >= 6:
            input.integrator_num_iter = args.integer(3)
            input.has_integrator_num_iter = True
            input.integrator_min_step = args.number(4)
            input.has_integrator_min_step = True
            input.integrator_max_step = args.number(5)
            input.has_integrator_max_step = True
        if kind == "MinUnbalDispNorm":
            input.min_unbal_disp_norm = MinUnbalDispNorm(
                input.integrator_step,
                1 if input.integrator_num_iter == 0 else input.integrator_num_iter,
                input.integrator_min_step,
                input.integrator_max_step,
                determinant,
            )
    elif kind == "DisplacementControl":
        var initial = n in [6, 9] and args.token(n - 1) == "-initial"
        var end = n - Int(initial)
        require(end in [5, 8], "DisplacementControl integrator form")
        input.integrator_node = args.integer(2)
        input.integrator_dof = args.integer(3)
        input.integrator_du = args.number(4)
        input.has_integrator_du = True
        input.integrator_initial_tangent = initial
        if end == 8:
            input.integrator_num_iter = args.integer(5)
            input.has_integrator_num_iter = True
            input.integrator_min_du = args.number(6)
            input.has_integrator_min_du = True
            input.integrator_max_du = args.number(7)
            input.has_integrator_max_du = True
            input.integrator_signed_bounds = True
    elif kind in ["ArcLength", "ArcLength1"]:
        require(n == 4, kind + " integrator form")
        var length = args.number(2)
        var alpha = args.number(3)
        input.arc_length = ArcLength(length * length, alpha * alpha, kind == "ArcLength1")
    elif kind == "EQPath":
        require(n == 4, kind + " integrator form")
        var method = args.integer(3)
        expect(1 <= method <= 9, "EQPath method must be between 1 and 9")
        input.eq_path = EQPath(args.number(2), method)
    else:
        require(3 <= n <= 6, "HSConstraint integrator form")
        input.hs_constraint = HSConstraint(
            args.number(2),
            optional_number(args, n, 3, 1.0),
            optional_number(args, n, 4, 1.0),
            optional_number(args, n, 5, 1.0),
        )
    return input^


def empty_analysis_response(builder: CaseBuilder, command: String, python: Bool) raises -> Reply:
    ref state = builder.analysis_state
    var has_analysis = state.static_analysis or state.transient_analysis
    if command == "systemSize":
        if state.has_system or has_analysis:
            return Reply(0)
        if python:
            raise Error("no system is set")
        return Reply(clear=True)
    if command == "nodeDOFs":
        raise Error("nodeDOFs DOF group null")
    if not state.has_test and (not has_analysis or state.linear_algorithm):
        raise Error("no convergence test")
    if command == "testIter":
        return Reply(0)
    var tag = nonlinear_test_type_tag(state.test_type)
    var count = convergence_norm_count(tag, state.max_iterations)
    return Reply(List[Float64](length=count, fill=0.0))
