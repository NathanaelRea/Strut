from solver.run_case.input_types import nonlinear_test_type_tag
from std.math import isfinite
from solver.run_case.input_types import (
    SolverAttemptInput,
    StageInput,
    analysis_system_tag,
    numberer_tag,
)
from tag_types import AnalysisTypeTag, ConstraintHandlerTag, IntegratorTypeTag
from engine_api.case_builder import CaseBuilder, require_builder


def analyze(mut self: CaseBuilder, steps: Int) raises:
    require_builder(
        self.analysis_state.static_analysis
        and steps > 0
        and self.analysis_state.steps == 0
        and Bool(self.analysis_state.step)
        and self.input.pattern.has_pattern
    )
    require_builder(
        self.analysis_state.static_analysis and isfinite(self.analysis_state.step.value())
    )
    self.analysis_state.steps = steps


def finish_static_analysis(mut self: CaseBuilder) raises:
    require_builder(self.analysis_state.steps > 0 and len(self.input.elements) > 0)
    require_builder(
        len(self.input.mp_constraints) == 0
        or self.input.analysis.constraints_tag == ConstraintHandlerTag.Transformation
    )
    self.input.analysis.type = "staged"
    self.input.analysis.type_tag = AnalysisTypeTag.Staged
    var attempt = SolverAttemptInput()
    attempt.algorithm = self.input.analysis.algorithm
    attempt.algorithm_tag = self.input.analysis.algorithm_tag
    self.input.analysis.solver_chain_count = 1
    self.input.analysis_solver_chain_pool.append(attempt)

    var stage = StageInput()
    stage.analysis.constraints = self.input.analysis.constraints
    stage.analysis.constraints_tag = self.input.analysis.constraints_tag
    stage.analysis.type = "static_nonlinear"
    stage.analysis.type_tag = AnalysisTypeTag.StaticNonlinear
    stage.analysis.steps = self.analysis_state.steps
    stage.analysis.system = self.analysis_state.system
    stage.analysis.system_tag = analysis_system_tag(self.analysis_state.system)
    stage.analysis.numberer_tag = numberer_tag(self.analysis_state.numberer)
    stage.analysis.integrator_type = "LoadControl"
    stage.analysis.integrator_tag = IntegratorTypeTag.LoadControl
    stage.analysis.integrator_step = self.analysis_state.step.value()
    stage.analysis.has_integrator_step = True
    stage.analysis.integrator_min_step = self.analysis_state.step.value()
    stage.analysis.integrator_max_step = self.analysis_state.step.value()
    if self.analysis_state.load_control_bounds:
        var (iterations, min_step, max_step) = self.analysis_state.load_control_bounds.value()
        stage.analysis.integrator_num_iter = iterations
        stage.analysis.has_integrator_num_iter = True
        stage.analysis.integrator_min_step = min_step
        stage.analysis.has_integrator_min_step = True
        stage.analysis.integrator_max_step = max_step
        stage.analysis.has_integrator_max_step = True
    stage.analysis.test_type = self.analysis_state.test_type
    stage.analysis.test_type_tag = nonlinear_test_type_tag(self.analysis_state.test_type)
    stage.analysis.test_options = self.analysis_state.test_options
    stage.analysis.tol = self.analysis_state.tolerance
    stage.analysis.max_iters = self.analysis_state.max_iterations
    stage.analysis.solver_chain_count = 1
    attempt.test_type = stage.analysis.test_type
    attempt.test_type_tag = stage.analysis.test_type_tag
    attempt.test_options = stage.analysis.test_options
    attempt.tol = stage.analysis.tol
    attempt.max_iters = stage.analysis.max_iters
    stage.analysis_solver_chain_pool.append(attempt)
    stage.pattern = self.input.pattern
    stage.loads = self.input.loads.copy()
    self.input.stages.append(stage^)
