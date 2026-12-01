from std.ffi import external_call
from frontends.tcl.files import read_script_source
from solver.run_case.analysis.arc_length import ArcLength
from solver.run_case.analysis.eq_path import EQPath
from solver.run_case.analysis.hs_constraint import HSConstraint
from solver.run_case.analysis.min_unbal_disp_norm import MinUnbalDispNorm
from solver.run_case.input_types import (
    AnalysisInput,
    SolverAttemptInput,
    analysis_algorithm_tag,
    integrator_type_tag,
    nonlinear_test_type_tag,
)
from solver.run_case.nonlinear_line_search import LineSearchKind
from solver.run_case.nonlinear_acceleration import HallMethod, NewtonTangent
from tag_types import AnalysisAlgorithmTag, IntegratorTypeTag
from std.math import isfinite
from engine_api.case_builder import CaseBuilder
from frontends.tcl.retry_parser import STEP_RETRY_PARSER
from engine_api.builder.modal import set_modal_damping, solve_eigen
from solver.run_case.input_types import canonical_analysis_system_name, constraint_handler_tag
from solver.run_case.nonlinear_convergence import ConvergenceTestOptions
from frontends.tcl.arguments import (
    Raw,
    Words,
    eval,
    expect,
    require,
    word,
    integer,
    number,
    result,
    result_string,
    optional_integer,
    list_items,
    optional_number,
)
from engine_api.builder.analysis import (
    analyze,
    load_const,
    set_system,
    set_initial_state,
    set_time,
    wipe_analysis,
)


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "system":
        expect(n >= 2, "system expects a solver name")
        var name = word(w, 1)
        require(
            name
            in [
                "BandGeneral",
                "BandGEN",
                "BandGen",
                "BandSPD",
                "ProfileSPD",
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
            ],
            "system solver " + name,
        )
        var kind = canonical_analysis_system_name(name)
        var options: List[String] = []
        for i in range(2, n):
            options.append(word(w, i))
        set_system(s, kind, options^)
    elif command == "numberer":
        require(n == 2 and word(w, 1) in ["RCM", "Plain"])
        s.analysis_state.numberer = word(w, 1)
    elif command == "constraints":
        expect(n >= 2, "constraints expects a handler")
        var kind = word(w, 1)
        if kind == "Penalty":
            expect(n >= 4, "constraints Penalty expects SP and MP coefficients")
            require(n == 4, "constraints Penalty trailing options")
            var sp = number(interp, w, 2)
            var mp = number(interp, w, 3)
            require(
                isfinite(sp) and isfinite(mp) and sp > 0 and mp > 0,
                "Penalty coefficients must be positive",
            )
            s.analysis_state.penalty_sp = sp
            s.analysis_state.penalty_mp = mp
        else:
            require(
                kind == "Transformation" or (n == 2 and kind in ["Plain", "Lagrange"]),
                "constraints " + kind,
            )
        s.analysis_state.has_constraints = True
        s.input.analysis.constraints = kind
        s.input.analysis.constraints_tag = constraint_handler_tag(kind)
    elif command == "algorithm":
        s.analysis_state.algorithm = _algorithm(interp, n, w)
        s.analysis_state.linear_algorithm = word(w, 1) == "Linear"
    elif command == "analysis":
        expect(n >= 2, "analysis expects a type")
        require(n == 2, "analysis options")
        var kind = word(w, 1)
        require(kind in ["Static", "Transient"], "analysis " + kind)
        s.analysis_state.preserve_newmark_on_initial_state_reset = False
        s.analysis_state.static_analysis = kind == "Static"
        s.analysis_state.transient_analysis = kind == "Transient"
        s.analysis_state.eigen_initialized_transient = False
    elif command == "test":
        var (kind, tolerance, max_iterations, options) = _test(interp, n, w)
        s.analysis_state.test_type = kind
        s.analysis_state.test_options = options
        s.analysis_state.tolerance = tolerance
        s.analysis_state.max_iterations = max_iterations
    elif command == "integrator":
        expect(n >= 2, "integrator type is required")
        var kind = word(w, 1)
        var static = kind in [
            "LoadControl",
            "DisplacementControl",
            "ArcLength",
            "ArcLength1",
            "EQPath",
            "MinUnbalDispNorm",
            "HSConstraint",
        ]
        if static:
            s.analysis_state.integrator = _static_integrator(interp, n, w, kind)
        else:
            s.analysis_state.integrator = _transient_integrator(interp, n, w, kind)
            if kind == "Newmark":
                s.analysis_state.eigen_initialized_transient = False
        s.analysis_state.preserve_newmark_on_initial_state_reset = False
        s.analysis_state.static_integrator = static
        s.analysis_state.load_control_has_run = False
        s.analysis_state.static_path_has_run = False
    elif command == "wipeAnalysis":
        require(n == 1, "wipeAnalysis options")
        wipe_analysis(s)
    elif command == "setTime":
        expect(n >= 2, "setTime expects one value")
        require(n == 2, "setTime trailing options")
        set_time(s, number(interp, w, 1))
    elif command == "InitialStateAnalysis":
        require(n == 2 and word(w, 1) in ["on", "off"], "InitialStateAnalysis form")
        set_initial_state(s, word(w, 1) == "on")
    elif command == "initialize":
        require(n == 1, "initialize options")
        s.analysis_state.pending_initialize = True
    elif command == "loadConst":
        require(n == 3 and word(w, 1) == "-time", "loadConst form (expected -time value)")
        load_const(s, number(interp, w, 2))
    elif command == "eigen":
        expect(n >= 2, "eigen requires a mode count")
        var modes = integer(interp, w, n - 1)
        require(modes > 0, "eigen with a nonpositive mode count")
        var standard = False
        var largest = False
        var lapack = False
        for i in range(1, n - 1):
            var flag = word(w, i).lower()
            while flag.startswith("-"):
                var stripped = String(flag[byte=1:])
                flag = stripped^
            if flag in ["standard", "frequency", "generalized"]:
                standard = flag == "standard"
            elif flag == "findlargest":
                largest = True
            elif flag in [
                "fullgenlapack",
                "fullgenlapackeigen",
                "symmbandlapack",
                "symmbandlapackeigen",
            ]:
                lapack = True
        var values = solve_eigen(s, modes, standard, largest and not lapack)
        var text = String(values[0])
        for i in range(1, len(values)):
            text += " " + String(values[i])
        result(interp, text)
    elif command == "modalDamping":
        expect(n >= 2, "modalDamping expects damping ratios")
        var ratios: List[Float64] = []
        for i in range(1, min(n, s.analysis_state.eigen_modes + 1)):
            ratios.append(number(interp, w, i))
        set_modal_damping(s, ratios^)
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
        require(n == (3 if s.analysis_state.transient_analysis else 2), "analyze argument form")
        var dt: Optional[Float64] = None
        if n == 3:
            dt = number(interp, w, 2)
        var steps = integer(interp, w, 1)
        var retry = _step_retry(s, interp, n, w, steps)
        var limit: Optional[Float64] = None
        if steps == 1 and s.analysis_state.integrator:
            var integrator = s.analysis_state.integrator.value()
            if integrator.integrator_tag == IntegratorTypeTag.DisplacementControl:
                limit = _displacement_limit(interp, integrator)
        analyze(s, steps, dt, retry[0], retry[1], limit)
        result(interp, "0")
    elif command == "nodeDisp":
        expect(n >= 2 and s.dimension > 0, "nodeDisp expects a node id")
        var node = integer(interp, w, 1)
        if n >= 3:
            var dof = integer(interp, w, 2)
            result(interp, String(s.analysis_state.displacements.get((node, dof), 0.0)))
        else:
            var values = String()
            for i in range(s.dofs):
                if i > 0:
                    values += " "
                values += String(s.analysis_state.displacements.get((node, i + 1), 0.0))
            result(interp, values)


def _test(
    interp: Raw, n: Int, w: Words
) raises -> Tuple[String, Float64, Int, ConvergenceTestOptions]:
    expect(n >= 2, "test type is required")
    var kind = word(w, 1)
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
    var tolerance = 0.0 if fixed else number(interp, w, 2)
    var max_iterations = integer(interp, w, end - 1)
    require(
        max_iterations > 0 and (fixed or tolerance != 0.0),
        "test " + kind + " requires positive maxIters and nonzero tolerance",
    )
    var options = ConvergenceTestOptions(
        optional_integer(interp, w, n, end + 1, 2),
        optional_integer(interp, w, n, end, 0),
    )
    if combined:
        options.unbalance_tol = number(interp, w, 3)
        options.max_incr = optional_integer(interp, w, n, end + 2, -1)
    elif n == end + 3:
        var max_tol = number(interp, w, end + 2)
        if absolute:
            options.max_tol = max_tol
    return (kind, tolerance, max_iterations, options)


def _load_retry_parser(interp: Raw) -> Bool:
    # Define the retry parser procs once per interpreter. Redefining them on
    # every analyze call made Tcl recompile them once per step.
    if eval(interp, "llength [info procs ::strut_retry::policy]") == 0:
        if result_string(interp) == "1":
            return True
    return eval(interp, STEP_RETRY_PARSER) == 0


def _set_retry_variable(interp: Raw, var name: String, value: Raw) raises:
    var key = name.as_c_string_span()
    var written = external_call["Tcl_SetVar2Ex", Int](interp, key.ptr(), Int(0), value, Int32(0))
    require(written != 0, "analyze retry context")


def _step_retry(
    s: CaseBuilder, interp: Raw, n: Int, w: Words, steps: Int
) raises -> Tuple[List[SolverAttemptInput], Optional[Tuple[Float64, Int]]]:
    # The batch interpreter reports success. Inspect the branch that would
    # handle a failed step so the engine can try it at the actual failure.
    var no_continuation: Optional[Tuple[Float64, Int]] = None
    require(
        eval(
            interp,
            """
            set ::strut_retry_frame [info frame -1]
            if {[dict exists $::strut_retry_frame file]} {
                dict get $::strut_retry_frame file
            } else {
                info script
            }
        """,
        )
        == 0,
        "analyze script context",
    )
    var path = result_string(interp)
    var source: String
    if path != "":
        source = read_script_source(interp, path)
    else:
        require(
            eval(
                interp,
                """
                if {[dict exists $::strut_retry_frame proc]} {
                    info body [dict get $::strut_retry_frame proc]
                }
            """,
            )
            == 0,
            "analyze procedure context",
        )
        source = result_string(interp)
    var retry = String(
        "set\\s+(\\w+)\\s+\\[\\s*analyze\\s+[^\\]]+\\]"
        ".*if\\s+\\{\\s*\\$\\1\\s*!=\\s*0\\s*\\}.*\\[\\s*analyze\\s+"
    )
    var source_bytes = source.as_c_string_span()
    var retry_bytes = retry.as_c_string_span()
    require(_load_retry_parser(interp), "analyze retry parser")
    _set_retry_variable(
        interp,
        "::strut_retry::source",
        external_call["Tcl_NewStringObj", Raw](source_bytes.ptr(), source.byte_length()),
    )
    _set_retry_variable(
        interp,
        "::strut_retry::pattern",
        external_call["Tcl_NewStringObj", Raw](retry_bytes.ptr(), retry.byte_length()),
    )
    require(
        eval(interp, "::strut_retry::has_retry $::strut_retry::source $::strut_retry::pattern")
        == 0,
        "analyze retry parser",
    )
    if result_string(interp) != "1":
        return (List[SolverAttemptInput](), no_continuation)
    _set_retry_variable(
        interp,
        "::strut_retry::args",
        external_call["Tcl_NewListObj", Raw](n - 1, w.unsafe_offset(1)),
    )
    var frame3d = "1" if s.dimension == 3 else "0"
    var inspect = String(
        "::strut_retry::policy $::strut_retry::source [dict get $::strut_retry_frame line] ",
        "$::strut_retry::args ",
        frame3d,
        " [info level]",
    )
    require(
        eval(interp, inspect^) == 0,
        "analyze with unsupported Tcl step retry: " + result_string(interp),
    )
    var object = external_call["Tcl_GetObjResult", Raw](interp)
    var count: Int = 0
    var policy = w
    require(
        external_call["Tcl_ListObjGetElements", Int32](
            interp, object, Pointer(to=count), Pointer(to=policy)
        )
        == 0,
        "analyze retry policy",
    )
    var attempts: List[SolverAttemptInput] = []
    if count == 0:
        return (attempts^, no_continuation)
    var continue_steps = integer(interp, policy, 0) == 1
    var (len_attempts, attempt_items) = list_items(interp, policy, 1)
    for i in range(len_attempts):
        var (_, words) = list_items(interp, attempt_items, i)
        var (algorithm_count, algorithm_words) = list_items(interp, words, 0)
        var attempt = _algorithm(interp, algorithm_count, algorithm_words)
        attempt.test_type = s.analysis_state.test_type
        attempt.test_type_tag = nonlinear_test_type_tag(attempt.test_type)
        attempt.tol = s.analysis_state.tolerance
        attempt.max_iters = s.analysis_state.max_iterations
        attempt.test_options = s.analysis_state.test_options
        var (test_count, test_words) = list_items(interp, words, 1)
        if test_count > 0:
            var (kind, tolerance, max_iterations, options) = _test(interp, test_count, test_words)
            var option_start = 5 if kind in ["NormDispAndUnbalance", "NormDispOrUnbalance"] else (
                3 if kind == "FixedNumIter" else 4
            )
            if kind == attempt.test_type:
                if options.print_flag == 0:
                    options.print_flag = attempt.test_options.print_flag
                if test_count <= option_start + 1:
                    options.norm_type = attempt.test_options.norm_type
                if test_count < option_start + 3:
                    options.max_tol = attempt.test_options.max_tol
                    options.max_incr = attempt.test_options.max_incr
            attempt.test_type = kind
            attempt.test_type_tag = nonlinear_test_type_tag(kind)
            attempt.tol = tolerance
            attempt.max_iters = max_iterations
            attempt.test_options = options
        attempts.append(attempt)
    if len(attempts) > 0 and continue_steps and s.analysis_state.static_analysis:
        var target = 0.0
        var max_steps = 0
        var integrator = s.analysis_state.integrator.value()
        if integrator.integrator_tag == IntegratorTypeTag.DisplacementControl:
            target = abs(Float64(steps) * integrator.integrator_du)
            if eval(interp, "set Dmax") == 0:
                try:
                    target = abs(Float64(result_string(interp)))
                except:
                    pass
            if target > 0.0 and integrator.integrator_du != 0.0:
                max_steps = Int(target / abs(integrator.integrator_du)) + 2
        if max_steps <= 500:
            return (attempts^, Optional(Tuple(target, max_steps)))
    return (attempts^, no_continuation)


def _displacement_limit(interp: Raw, integrator: AnalysisInput) raises -> Optional[Float64]:
    var outer = String()
    if eval(interp, "dict get [info frame -2] cmd") == 0:
        outer = result_string(interp)
    if not outer.startswith("while "):
        # Tcl can inline a sourced loop and omit its frame.
        if eval(interp, "dict get $::strut_retry_frame file") != 0:
            return None
        var path = result_string(interp)
        var source = read_script_source(interp, path)
        if "while " not in source or "nodeDisp" not in source:
            return None
        require(_load_retry_parser(interp), "displacement loop parser")
        var source_bytes = source.as_c_string_span()
        _set_retry_variable(
            interp,
            "::strut_retry::source",
            external_call["Tcl_NewStringObj", Raw](source_bytes.ptr(), source.byte_length()),
        )
        require(
            eval(
                interp,
                """
            ::strut_retry::enclosing_loop $::strut_retry::source [dict get $::strut_retry_frame line]
        """,
            )
            == 0,
            "displacement loop source",
        )
        outer = result_string(interp)
    if not outer.startswith("while ") or "nodeDisp" not in outer:
        return None
    require(_load_retry_parser(interp), "displacement loop parser")
    var bytes = outer.as_c_string_span()
    _set_retry_variable(
        interp,
        "::strut_retry::outer",
        external_call["Tcl_NewStringObj", Raw](bytes.ptr(), outer.byte_length()),
    )
    var inspect = String(
        "::strut_retry::displacement_limit $::strut_retry::outer ",
        integrator.integrator_node,
        " ",
        integrator.integrator_dof,
        " ",
        "1" if integrator.integrator_du > 0.0 else "0",
        " [info level]",
    )
    require(eval(interp, inspect^) == 0, "displacement loop condition")
    var limit = result_string(interp)
    if limit == "":
        return None
    return Float64(limit)


def _algorithm(interp: Raw, n: Int, w: Words) raises -> SolverAttemptInput:
    expect(n >= 2, "algorithm expects a name")
    var kind = word(w, 1)
    var attempt = SolverAttemptInput()
    if kind in ["NewtonHall", "NewtonHallM"]:
        attempt.algorithm = "NewtonHallM"
        attempt.algorithm_tag = AnalysisAlgorithmTag.NewtonHallM
        expect(n >= 3, "NewtonHallM requires an initial factor")
        attempt.acceleration.initial_weight = number(interp, w, 2)
        attempt.acceleration.hall_method = HallMethod.Exponential
        var c = 100.0
        var i = 3
        while i < n:
            var method = word(w, i).lower()
            expect(i + 1 < n, "NewtonHallM method requires a value")
            var value = number(interp, w, i + 1)
            i += 2
            if method == "-exp":
                attempt.acceleration.hall_alpha = value
            elif method == "-sigmoid":
                expect(i < n, "NewtonHallM sigmoid requires a midpoint")
                attempt.acceleration.hall_method = HallMethod.Sigmoid
                attempt.acceleration.hall_alpha = value
                c = number(interp, w, i)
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
        attempt.acceleration.fixed_iterations = max(0, optional_integer(interp, w, n, 2, 2))
        var multiplier = optional_number(interp, w, n, 3, 1.0)
        var initial = False
        for i in range(4, n):
            var option = word(w, i)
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
    if kind in ["SecantNewton", "RaphsonNewton", "PeriodicNewton"]:
        attempt.algorithm = kind
        attempt.algorithm_tag = analysis_algorithm_tag(kind)
        var i = 2
        while i < n:
            var option = word(w, i)
            i += 1
            if kind == "SecantNewton" and option == "-initial":
                continue
            require(i < n, kind + " option " + option)
            if option in ["-iterate", "-increment"]:
                var value = word(w, i)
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
                attempt.acceleration.max_dim = integer(interp, w, i)
                attempt.krylov_max_dim = attempt.acceleration.max_dim
            elif option == "-numTerms" and kind == "SecantNewton":
                attempt.acceleration.terms = integer(interp, w, i)
            elif option in ["-cutOut", "-cutout"] and kind == "SecantNewton":
                require(i + 1 < n, kind + " " + option + " expects R1 and R2")
                attempt.acceleration.cut_out = True
                attempt.acceleration.r1 = number(interp, w, i)
                attempt.acceleration.r2 = number(interp, w, i + 1)
                i += 1
            else:
                require(False, "algorithm " + kind + " option " + option)
            i += 1
        return attempt
    if kind == "Broyden":
        attempt.algorithm = kind
        attempt.algorithm_tag = AnalysisAlgorithmTag.Broyden
        for i in range(2, n - 1):
            if word(w, i) == "-count":
                attempt.broyden_count = Int(number(interp, w, i + 1))
                break
        return attempt
    if kind == "Linear":
        require(n == 2, "algorithm Linear options")
        kind = "Newton"
    elif kind in ["Newton", "ModifiedNewton"]:
        require(n == 2 or (n == 3 and word(w, 2) == "-initial"), "algorithm " + kind + " options")
        if n == 3:
            kind = "ModifiedNewtonInitial"
    elif kind == "BFGS":
        attempt.broyden_count = -1
    else:
        require(kind in ["KrylovNewton", "NewtonLineSearch"], "algorithm " + kind)
    attempt.algorithm = kind
    attempt.algorithm_tag = analysis_algorithm_tag(kind)
    if kind == "NewtonLineSearch" and n == 3 and not word(w, 2).startswith("-"):
        var alpha = number(interp, w, 2)
        if alpha > 0.0:
            attempt.line_search.tol = alpha
        return attempt
    var i = 2
    while i < n:
        var option = word(w, i)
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
            attempt.broyden_count = integer(interp, w, i)
        elif kind == "KrylovNewton" and option == "-maxDim":
            attempt.krylov_max_dim = Int(number(interp, w, i))
        elif kind == "NewtonLineSearch":
            if option == "-type":
                var search = word(w, i)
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
                attempt.line_search.tol = number(interp, w, i)
            elif option == "-maxIter":
                attempt.line_search.max_iters = integer(interp, w, i)
            elif option == "-minEta":
                attempt.line_search.min_eta = number(interp, w, i)
            elif option == "-maxEta":
                attempt.line_search.max_eta = number(interp, w, i)
            elif option == "-pFlag":
                attempt.line_search.print_flag = integer(interp, w, i)
            else:
                require(False, "NewtonLineSearch option " + option)
        else:
            require(False, "algorithm " + kind + " option " + option)
        i += 1
    return attempt


def _transient_integrator(interp: Raw, n: Int, w: Words, kind: String) raises -> AnalysisInput:
    var input = AnalysisInput()
    input.integrator_type = kind
    input.integrator_tag = integrator_type_tag(kind)
    var end = n
    if (
        kind in ["HHTExplicit", "KRAlphaExplicit", "AlphaOS", "AlphaOSGeneralized"]
        and n > 2
        and word(w, n - 1) == "-updateElemDisp"
    ):
        input.integrator_update_element_disp = True
        end -= 1
    if kind == "Newmark":
        require(n == 4 or (n == 6 and word(w, 4) == "-form"), "Newmark integrator form")
        input.integrator_gamma = number(interp, w, 2)
        input.integrator_beta = number(interp, w, 3)
        if n == 6:
            var form = word(w, 5).upper()
            require(form.byte_length() > 0, "Newmark integration form")
            input.integrator_form = String(form[byte=0:1])
            require(input.integrator_form in ["D", "V", "A"], "Newmark integration form " + form)
    elif kind in ["HHT", "GeneralizedAlpha", "AlphaOS"]:
        var alpha_count = 2 if kind == "GeneralizedAlpha" else 1
        require(end in [2 + alpha_count, 4 + alpha_count], kind + " integrator form")
        input.integrator_alpha_f = number(interp, w, 2 + alpha_count - 1)
        if alpha_count == 2:
            input.integrator_alpha_m = number(interp, w, 2)
        var difference = input.integrator_alpha_m - input.integrator_alpha_f
        var base = 1.0 + difference
        input.integrator_gamma = 0.5 + difference
        input.integrator_beta = 0.25 * base * base
        if end == 4 + alpha_count:
            input.integrator_gamma = number(interp, w, end - (2 if kind == "HHT" else 1))
            input.integrator_beta = number(interp, w, end - (1 if kind == "HHT" else 2))
    elif kind in ["KRAlphaExplicit", "AlphaOSGeneralized"]:
        if kind == "AlphaOSGeneralized" and end == 6:
            input.integrator_alpha_m = number(interp, w, 2)
            input.integrator_alpha_f = number(interp, w, 3)
            input.integrator_beta = number(interp, w, 4)
            input.integrator_gamma = number(interp, w, 5)
        else:
            require(end == 3, kind + " integrator form")
            var rho = number(interp, w, 2)
            expect(rho != -1.0, kind + " rho_inf must differ from -1")
            input.integrator_alpha_m = (2.0 - rho) / (1.0 + rho)
            input.integrator_alpha_f = 1.0 / (1.0 + rho)
            input.integrator_gamma = 0.5 * (3.0 - rho) / (1.0 + rho)
            input.integrator_beta = 1.0 / (1.0 + rho) / (1.0 + rho)
    elif kind == "HHTExplicit":
        require(end in [3, 4], kind + " integrator form")
        input.integrator_alpha_f = number(interp, w, 2)
        input.integrator_gamma = optional_number(interp, w, end, 3, 0.5)
    elif kind == "NewmarkExplicit":
        require(n == 3, kind + " integrator form")
        input.integrator_gamma = number(interp, w, 2)
    elif kind == "BackwardEuler":
        require(n in [2, 3], kind + " integrator form")
        input.integrator_euler_option = optional_integer(interp, w, n, 2, 0)
    elif kind == "WilsonTheta":
        require(n == 3, kind + " integrator form")
        input.integrator_theta = number(interp, w, 2)
    elif kind == "Collocation":
        require(n in [3, 5], kind + " integrator form")
        var theta = number(interp, w, 2)
        input.integrator_theta = theta
        if n == 5:
            input.integrator_beta = number(interp, w, 3)
            input.integrator_gamma = number(interp, w, 4)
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
                "Bathe",
                "Houbolt",
                "CentralDifference",
                "ExplicitDifference",
                "Explicitdifference",
            ],
            "integrator " + kind,
        )
    return input^


def _static_integrator(interp: Raw, n: Int, w: Words, kind: String) raises -> AnalysisInput:
    var input = AnalysisInput()
    input.integrator_type = kind
    input.integrator_tag = integrator_type_tag(kind)
    if kind in ["LoadControl", "MinUnbalDispNorm"]:
        var determinant = (
            kind == "MinUnbalDispNorm" and n >= 4 and word(w, n - 1) in ["-det", "-determinant"]
        )
        var end = n - Int(determinant)
        if kind == "LoadControl":
            expect(end >= 3, "LoadControl requires a load increment")
            for i in range(3, end):
                var option = word(w, i)
                if option.startswith("-") and option.byte_length() > 1:
                    var letter = Int(option.as_bytes()[1])
                    require(
                        not (65 <= letter <= 90 or 97 <= letter <= 122),
                        "LoadControl option " + option,
                    )
        else:
            require(end == 6 or (end == 3 and not determinant), kind + " integrator form")
        input.integrator_step = number(interp, w, 2)
        expect(isfinite(input.integrator_step), kind + " requires a finite step")
        input.has_integrator_step = True
        input.integrator_min_step = input.integrator_step
        input.integrator_max_step = input.integrator_step
        if end >= 6:
            input.integrator_num_iter = integer(interp, w, 3)
            input.has_integrator_num_iter = True
            input.integrator_min_step = number(interp, w, 4)
            input.has_integrator_min_step = True
            input.integrator_max_step = number(interp, w, 5)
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
        var initial = n in [6, 9] and word(w, n - 1) == "-initial"
        var end = n - Int(initial)
        require(end in [5, 8], "DisplacementControl integrator form")
        input.integrator_node = integer(interp, w, 2)
        input.integrator_dof = integer(interp, w, 3)
        input.integrator_du = number(interp, w, 4)
        input.has_integrator_du = True
        input.integrator_initial_tangent = initial
        if end == 8:
            input.integrator_num_iter = integer(interp, w, 5)
            input.has_integrator_num_iter = True
            input.integrator_min_du = number(interp, w, 6)
            input.has_integrator_min_du = True
            input.integrator_max_du = number(interp, w, 7)
            input.has_integrator_max_du = True
            input.integrator_signed_bounds = True
    elif kind in ["ArcLength", "ArcLength1"]:
        require(n == 4, kind + " integrator form")
        var length = number(interp, w, 2)
        var alpha = number(interp, w, 3)
        input.arc_length = ArcLength(length * length, alpha * alpha, kind == "ArcLength1")
    elif kind == "EQPath":
        require(n == 4, kind + " integrator form")
        var method = integer(interp, w, 3)
        expect(1 <= method <= 9, "EQPath method must be between 1 and 9")
        input.eq_path = EQPath(number(interp, w, 2), method)
    else:
        require(3 <= n <= 6, "HSConstraint integrator form")
        input.hs_constraint = HSConstraint(
            number(interp, w, 2),
            optional_number(interp, w, n, 3, 1.0),
            optional_number(interp, w, n, 4, 1.0),
            optional_number(interp, w, n, 5, 1.0),
        )
    return input^
