from tuning.numerics import (
    FALLBACK_MIN_ITERATIONS,
    FALLBACK_ITERATION_MULTIPLIER,
    FALLBACK_MIN_TOLERANCE,
)
from std.os import abort
from tag_types import AnalysisAlgorithmTag, NonlinearAlgorithmMode, NonlinearTestTypeTag
from solver.run_case.input_types import AnalysisInput, SolverAttemptInput
from solver.run_case.nonlinear_acceleration import (
    AccelerationOptions,
    is_accelerated_newton,
    is_weighted_newton,
)
from solver.run_case.nonlinear_bfgs import is_bfgs
from solver.run_case.nonlinear_convergence import ConvergenceTestOptions, nonlinear_test_mode
from solver.run_case.nonlinear_line_search import LineSearchOptions


@fieldwise_init
struct ResolvedSolverAttempt(Movable):
    var algorithm_tag: Int
    var algorithm_mode: Int
    var test_mode: Int
    var test_options: ConvergenceTestOptions
    var max_iters: Int
    var tol: Float64
    var broyden_count: Int
    var line_search: LineSearchOptions
    var acceleration: AccelerationOptions
    var krylov_max_dim: Int
    var label: String


def _algorithm_mode(algorithm_tag: Int, algorithm: String, label: String) -> Int:
    if algorithm_tag == AnalysisAlgorithmTag.Newton or algorithm == "Linear":
        return NonlinearAlgorithmMode.Newton
    if algorithm_tag in [
        AnalysisAlgorithmTag.ModifiedNewton,
        AnalysisAlgorithmTag.ModifiedNewtonHall,
        AnalysisAlgorithmTag.ModifiedNewtonSecant,
    ]:
        return NonlinearAlgorithmMode.ModifiedNewton
    if (
        algorithm_tag == AnalysisAlgorithmTag.ModifiedNewtonInitial
        or algorithm_tag == AnalysisAlgorithmTag.BFGSInitial
    ):
        return NonlinearAlgorithmMode.ModifiedNewtonInitial
    if (
        algorithm_tag == AnalysisAlgorithmTag.Broyden
        or is_bfgs(algorithm_tag)
        or algorithm_tag == AnalysisAlgorithmTag.NewtonLineSearch
        or algorithm_tag == AnalysisAlgorithmTag.KrylovNewton
        or is_accelerated_newton(algorithm_tag)
        or is_weighted_newton(algorithm_tag)
    ):
        # These algorithms still use Newton tangents, but add their own
        # per-iteration correction logic below.
        return NonlinearAlgorithmMode.Newton
    abort("unsupported " + label + " algorithm: " + algorithm)


def _append_attempt(
    mut attempts: List[ResolvedSolverAttempt],
    attempt: SolverAttemptInput,
    label: String,
):
    if attempt.algorithm.byte_length() == 0:
        return
    var algorithm_mode = _algorithm_mode(attempt.algorithm_tag, attempt.algorithm, label)
    var test_mode = nonlinear_test_mode(attempt.test_type_tag, attempt.test_type, label)
    if attempt.max_iters < 1:
        abort(label + "_max_iters must be >= 1")
    attempts.append(
        ResolvedSolverAttempt(
            attempt.algorithm_tag,
            algorithm_mode,
            test_mode,
            attempt.test_options,
            attempt.max_iters,
            attempt.tol,
            attempt.broyden_count,
            attempt.line_search,
            attempt.acceleration,
            attempt.krylov_max_dim,
            label.copy(),
        )
    )


def _primary_input(analysis: AnalysisInput) -> SolverAttemptInput:
    var primary = SolverAttemptInput()
    primary.algorithm = analysis.algorithm
    primary.algorithm_tag = analysis.algorithm_tag
    primary.test_type = analysis.test_type
    primary.test_type_tag = analysis.test_type_tag
    primary.test_options = analysis.test_options
    primary.max_iters = analysis.max_iters
    primary.tol = analysis.tol
    return primary^


def _static_fallback(
    mut attempts: List[ResolvedSolverAttempt],
    analysis: AnalysisInput,
    has_force_beam_column2d: Bool,
    prefer_modified_newton_initial: Bool,
):
    # Static force-based columns retry with a modified tangent and a displacement test.
    if (
        analysis.has_solver_chain_override
        or len(attempts) != 1
        or is_bfgs(attempts[0].algorithm_tag)
    ):
        return

    var primary_algorithm_mode = attempts[0].algorithm_mode
    var auto_algorithm = ""
    var auto_algorithm_tag = AnalysisAlgorithmTag.Unknown
    var auto_test_type = analysis.test_type
    var auto_test_type_tag = analysis.test_type_tag
    var auto_max_iters = attempts[0].max_iters
    var auto_tol = attempts[0].tol
    if has_force_beam_column2d and (
        primary_algorithm_mode == NonlinearAlgorithmMode.Newton
        or primary_algorithm_mode == NonlinearAlgorithmMode.ModifiedNewton
    ):
        if primary_algorithm_mode == NonlinearAlgorithmMode.Newton:
            if prefer_modified_newton_initial:
                auto_algorithm = "ModifiedNewtonInitial"
                auto_algorithm_tag = AnalysisAlgorithmTag.ModifiedNewtonInitial
            else:
                auto_algorithm = "ModifiedNewton"
                auto_algorithm_tag = AnalysisAlgorithmTag.ModifiedNewton
        else:
            auto_algorithm = "ModifiedNewtonInitial"
            auto_algorithm_tag = AnalysisAlgorithmTag.ModifiedNewtonInitial
        auto_test_type = "NormDispIncr"
        auto_test_type_tag = NonlinearTestTypeTag.NormDispIncr
        if auto_max_iters < FALLBACK_MIN_ITERATIONS:
            auto_max_iters = FALLBACK_MIN_ITERATIONS
        if auto_max_iters < attempts[0].max_iters * FALLBACK_ITERATION_MULTIPLIER:
            auto_max_iters = attempts[0].max_iters * FALLBACK_ITERATION_MULTIPLIER
        auto_tol = attempts[0].tol
        if not prefer_modified_newton_initial and auto_tol < FALLBACK_MIN_TOLERANCE:
            auto_tol = FALLBACK_MIN_TOLERANCE
    elif primary_algorithm_mode != NonlinearAlgorithmMode.Newton:
        auto_algorithm = "Newton"
        auto_algorithm_tag = AnalysisAlgorithmTag.Newton
    if auto_algorithm.byte_length() == 0:
        return
    var fallback = _primary_input(analysis)
    fallback.algorithm = auto_algorithm^
    fallback.algorithm_tag = auto_algorithm_tag
    fallback.test_type = auto_test_type^
    fallback.test_type_tag = auto_test_type_tag
    fallback.max_iters = auto_max_iters
    fallback.tol = auto_tol
    _append_attempt(attempts, fallback, "static_nonlinear auto_fallback")


def _transient_fallback(mut attempts: List[ResolvedSolverAttempt], analysis: AnalysisInput):
    # Transient retries use a fresh Newton tangent with the analysis convergence test.
    if analysis.has_solver_chain_override or len(attempts) != 1:
        return
    if attempts[0].algorithm_mode == NonlinearAlgorithmMode.Newton or is_bfgs(
        attempts[0].algorithm_tag
    ):
        return
    var fallback = _primary_input(analysis)
    fallback.algorithm = "Newton"
    fallback.algorithm_tag = AnalysisAlgorithmTag.Newton
    fallback.max_iters = attempts[0].max_iters
    fallback.tol = attempts[0].tol
    _append_attempt(attempts, fallback, "transient_nonlinear auto_fallback")


def resolve_solver_chain(
    analysis: AnalysisInput,
    pool: List[SolverAttemptInput],
    transient: Bool,
    has_force_beam_column2d: Bool = False,
    prefer_modified_newton_initial: Bool = False,
) -> List[ResolvedSolverAttempt]:
    var label = "transient_nonlinear" if transient else "static_nonlinear"
    var attempts: List[ResolvedSolverAttempt] = []
    for i in range(analysis.solver_chain_count):
        _append_attempt(attempts, pool[analysis.solver_chain_offset + i], label + " solver_chain")
    if len(attempts) == 0:
        _append_attempt(attempts, _primary_input(analysis), label + " primary")
    # OpenSees surfaces the failure of these explicit ModifiedNewton options
    # to the caller. Any recovery algorithm must come from the input chain.
    if attempts[0].algorithm_tag in [
        AnalysisAlgorithmTag.ModifiedNewtonSecant,
        AnalysisAlgorithmTag.ModifiedNewtonHall,
    ] or (
        attempts[0].algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
        and attempts[0].acceleration.factor_once
    ):
        return attempts^
    if transient:
        _transient_fallback(attempts, analysis)
    else:
        _static_fallback(
            attempts, analysis, has_force_beam_column2d, prefer_modified_newton_initial
        )
    if len(attempts) == 0:
        abort(label + " solver_chain must contain at least one attempt")
    return attempts^
