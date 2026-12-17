from tuning.execution import (
    TCL_RETRY_MAX_STEPS,
    TCL_RETRY_STEP_MARGIN,
)
from std.ffi import external_call
from frontends.opensees.host import BatchStepOptions
from std.math import isfinite
from engine_api.case_builder import CaseBuilder
from solver.run_case.input_types import AnalysisInput, SolverAttemptInput, nonlinear_test_type_tag
from tag_types import IntegratorTypeTag
from frontends.opensees.args import require
from frontends.opensees.commands.analysis import read_algorithm, read_test
from .arguments import Raw, Words, TclArgs, eval, integer, list_items, result_string
from .files import read_script_source
from .retry_parser import STEP_RETRY_PARSER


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
    require(Int(written) != 0, "analyze retry context")


def step_retry(
    s: CaseBuilder, interp: Raw, n: Int, w: Words, steps: Int
) raises -> BatchStepOptions:
    # The batch interpreter reports success. Inspect the branch that would
    # handle a failed step so the engine can try it at the actual failure.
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
        return BatchStepOptions([], None, None)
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
        return BatchStepOptions(attempts^, None, None)
    var continue_steps = integer(interp, policy, 0) == 1
    var (len_attempts, attempt_items) = list_items(interp, policy, 1)
    for i in range(len_attempts):
        var (_, words) = list_items(interp, attempt_items, i)
        var (algorithm_count, algorithm_words) = list_items(interp, words, 0)
        var attempt = read_algorithm(
            algorithm_count, TclArgs(interp, algorithm_words, algorithm_count)
        )
        attempt.test_type = s.analysis_state.test_type
        attempt.test_type_tag = nonlinear_test_type_tag(attempt.test_type)
        attempt.tol = s.analysis_state.tolerance
        attempt.max_iters = s.analysis_state.max_iterations
        attempt.test_options = s.analysis_state.test_options
        var (test_count, test_words) = list_items(interp, words, 1)
        if test_count > 0:
            var (kind, tolerance, max_iterations, options) = read_test(
                test_count, TclArgs(interp, test_words, test_count)
            )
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
                max_steps = Int(target / abs(integrator.integrator_du)) + TCL_RETRY_STEP_MARGIN
        if max_steps <= TCL_RETRY_MAX_STEPS:
            return BatchStepOptions(attempts^, Optional(Tuple(target, max_steps)), None)
    return BatchStepOptions(attempts^, None, None)


def displacement_limit(interp: Raw, integrator: AnalysisInput) raises -> Optional[Float64]:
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
