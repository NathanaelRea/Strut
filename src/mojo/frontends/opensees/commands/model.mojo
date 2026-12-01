from ..reply import Reply
from ..state import CommandState
from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, require, expect
from engine_api.builder.model import declare_model


def handle[
    A: CommandArgs
](mut s: CaseBuilder, mut state: CommandState, command: String, args: A) raises -> Reply:
    var n = args.count()
    if command == "model":
        expect(n == 4 or n == 6, "expected model basic -ndm <ndm> ?-ndf <ndf>?")
        expect(
            args.word(2) == "-ndm" and (n == 4 or args.word(4) == "-ndf"),
            "expected model basic -ndm <ndm> ?-ndf <ndf>?",
        )
        require(
            args.word(1) in ["basic", "Basic", "BasicBuilder", "basicBuilder"],
            "model builder " + args.word(1),
        )
        var dimension = args.integer(3)
        require(1 <= dimension <= 3, "model dimension " + String(dimension))
        var dofs = args.integer(5) if n == 6 else 0
        if dofs == 0:
            dofs = dimension * (dimension + 1) // 2
        expect(dofs > 0, "model requires positive ndf")
        declare_model(s, dimension, dofs)
    elif command == "getNDM":
        expect(n == 1, "expected getNDM")
        if s.dimension > 0:
            return Reply(s.dimension)
    elif command == "wipe":
        expect(n == 1 or (n == 2 and args.word(1).lower() == "all"), "expected wipe ?all?")
        if s.analysis_state.steps == 0:
            s = CaseBuilder()
            state = CommandState(state.scoped_patterns)
    elif command == "puts":
        require(n == 2 or (n == 3 and (args.word(1) == "stdout" or args.word(1) == "stderr")))
    elif command == "print":
        # Batch conversion records print commands as metadata. The solver ignores it.
        pass
    return Reply()
