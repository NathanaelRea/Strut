from std.os.path import dirname
from std.pathlib import Path
from tag_types import IntegratorTypeTag
from engine_api.case_builder import CaseBuilder
from engine_api.builder.sections_state import FiberSectionState
from frontends.opensees.args import expect
from frontends.opensees.host import BatchStepOptions, CommandHost
from .arguments import TclArgs, eval, result_string
from .batch_analysis import displacement_limit, step_retry
from .fiber_body import read_fiber_body


struct TclHost(CommandHost):
    var args: TclArgs
    var speculative: Bool

    def __init__(out self, args: TclArgs, speculative: Bool = False):
        self.args = args
        self.speculative = speculative

    def input_path(self, name: String) raises -> String:
        if not name.startswith("/"):
            var interp = self.args.interp
            expect(
                eval(interp, "file normalize [file dirname [info script]]") == 0,
                result_string(interp),
            )
            var directory = Path(result_string(interp))
            while True:
                var candidate = directory / name
                if candidate.exists():
                    return String(candidate)
                var parent = Path(dirname(String(directory)))
                if String(parent) == String(directory):
                    break
                directory = parent
        return name.copy()

    def batch_step_options(self, s: CaseBuilder, steps: Int) raises -> BatchStepOptions:
        if self.speculative:
            # A retry must execute in Tcl so it can observe the failure and run its branch.
            return BatchStepOptions([], None, None)
        var args = self.args
        var options = step_retry(s, args.interp, args.size, args.words, steps)
        if steps == 1 and s.analysis_state.integrator:
            var integrator = s.analysis_state.integrator.value()
            if integrator.integrator_tag == IntegratorTypeTag.DisplacementControl:
                options.displacement_limit = displacement_limit(args.interp, integrator)
        return options^

    def has_fiber_body(self) -> Bool:
        return True

    def fiber_body(self, body: String) raises -> FiberSectionState:
        return read_fiber_body(self.args.interp, body)
