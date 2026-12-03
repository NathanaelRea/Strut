from std.testing import TestSuite, assert_equal, assert_true
from solver.run_case.input_types import AnalysisInput, SolverAttemptInput
from solver.run_case.nonlinear_broyden import BroydenHistory
from solver.run_case.nonlinear_krylov import KrylovHistory
from solver.run_case.nonlinear_solver_chain import resolve_solver_chain
from tag_types import AnalysisAlgorithmTag, NonlinearTestTypeTag


def test_solver_chain() raises:
    var analysis = AnalysisInput()
    analysis.algorithm = "ModifiedNewton"
    analysis.algorithm_tag = AnalysisAlgorithmTag.ModifiedNewton
    analysis.test_type = "NormUnbalance"
    analysis.test_type_tag = NonlinearTestTypeTag.NormUnbalance
    analysis.max_iters = 24
    analysis.tol = 1.0e-12
    var pool: List[SolverAttemptInput] = []
    var static_chain = resolve_solver_chain(analysis, pool, False, True)
    assert_equal(len(static_chain), 2)
    assert_equal(static_chain[0].label, "static_nonlinear primary")
    assert_equal(static_chain[1].algorithm_tag, AnalysisAlgorithmTag.ModifiedNewtonInitial)
    assert_equal(static_chain[1].test_mode, NonlinearTestTypeTag.NormDispIncr)
    assert_equal(static_chain[1].max_iters, 120)
    assert_equal(static_chain[1].tol, 1.0e-10)

    var transient_chain = resolve_solver_chain(analysis, pool, True)
    assert_equal(len(transient_chain), 2)
    assert_equal(transient_chain[1].label, "transient_nonlinear auto_fallback")
    assert_equal(transient_chain[1].algorithm_tag, AnalysisAlgorithmTag.Newton)
    assert_equal(transient_chain[1].test_mode, NonlinearTestTypeTag.NormUnbalance)
    assert_equal(transient_chain[1].max_iters, 24)
    assert_equal(transient_chain[1].tol, 1.0e-12)

    analysis.algorithm = "Newton"
    analysis.algorithm_tag = AnalysisAlgorithmTag.Newton
    var load_chain = resolve_solver_chain(analysis, pool, False, True, False)
    var displacement_chain = resolve_solver_chain(analysis, pool, False, True, True)
    assert_equal(load_chain[1].algorithm_tag, AnalysisAlgorithmTag.ModifiedNewton)
    assert_equal(displacement_chain[1].algorithm_tag, AnalysisAlgorithmTag.ModifiedNewtonInitial)
    assert_equal(displacement_chain[1].tol, analysis.tol)

    pool.append(SolverAttemptInput())
    var retry = SolverAttemptInput()
    retry.algorithm = "Broyden"
    retry.algorithm_tag = AnalysisAlgorithmTag.Broyden
    retry.broyden_count = 4
    pool.append(retry^)
    analysis.solver_chain_offset = 1
    analysis.solver_chain_count = 1
    analysis.has_solver_chain_override = True
    var explicit_chain = resolve_solver_chain(analysis, pool, False, True)
    assert_equal(len(explicit_chain), 1)
    assert_equal(explicit_chain[0].broyden_count, 4)
    assert_equal(explicit_chain[0].label, "static_nonlinear solver_chain")


def test_broyden_update() raises:
    var history = BroydenHistory()
    history.record_step([1.0, 0.0], 2)
    history.record_residual([3.0, 4.0], 2)
    history.form_residual_difference([1.0, 4.0], 2)
    assert_equal(history.residual_difference[0], -2.0)
    assert_equal(history.residual_difference[1], 0.0)
    history.secant = [-2.0, 0.0]
    var direction: List[Float64] = [4.0, 3.0]
    # p = 2 and s + z = [-1, 0], so the first component loses 2.
    history.update(direction)
    assert_equal(direction[0], 2.0)
    assert_equal(direction[1], 3.0)
    assert_equal(history.updates, 1)
    history.record_step([0.0, 1.0], 2)
    history.secant = [0.0, -4.0]
    direction = [8.0, 12.0]
    # The orthogonal second pair leaves the first correction intact and scales y by 1/4.
    history.update(direction)
    assert_equal(direction[0], 4.0)
    assert_equal(direction[1], 3.0)
    assert_equal(history.updates, 2)
    history.begin_cycle()
    assert_equal(history.updates, 0)
    assert_true(not history.has_step)


def test_krylov_update() raises:
    var history = KrylovHistory()
    history.push([3.0, 0.0], [3.0, 1.0], 2)
    var update: List[Float64] = [1.0, 2.0]
    # Av = [2, -2], and (Av dot r) / (Av dot Av) = -1/4.
    # r + c * (v - Av) = [0.75, 1.25], up to normal-equation regularization.
    assert_true(history.accelerate(update, 2))
    assert_true(abs(update[0] - 0.75) < 1.0e-11)
    assert_true(abs(update[1] - 1.25) < 1.0e-11)
    history.reset()
    assert_equal(len(history.updates), 0)
    history.push([3.0, 0.0], [3.0, 1.0], 2)
    update = [1.0, 2.0]
    history.accelerate_qr(update)
    assert_true(abs(update[0] - 0.75) < 1.0e-11)
    assert_true(abs(update[1] - 1.25) < 1.0e-11)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
