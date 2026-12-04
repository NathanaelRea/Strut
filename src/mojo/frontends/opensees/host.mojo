from .commands.log_file import write_diagnostic as write_native_diagnostic
from engine_api.case_builder import CaseBuilder
from engine_api.builder.sections_state import FiberSectionState
from solver.run_case.input_types import SolverAttemptInput


@fieldwise_init
struct BatchStepOptions(Movable):
    var attempts: List[SolverAttemptInput]
    var continuation: Optional[Tuple[Float64, Int]]
    var displacement_limit: Optional[Float64]


trait CommandHost:
    def write_diagnostic(self, message: String) raises:
        write_native_diagnostic(message)

    def python_semantics(self) -> Bool:
        return False

    def input_path(self, name: String) raises -> String:
        return name.copy()

    def batch_step_options(self, s: CaseBuilder, steps: Int) raises -> BatchStepOptions:
        return BatchStepOptions([], None, None)

    def has_fiber_body(self) -> Bool:
        return False

    def fiber_body(self, body: String) raises -> FiberSectionState:
        raise Error("unsupported scripted Fiber section body")


@fieldwise_init
struct DefaultHost(CommandHost):
    """Body-free commands and filesystem paths relative to the process cwd."""

    pass
