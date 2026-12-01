from engine_api.case_builder import CaseBuilder
from frontends.tcl.arguments import Raw, Words, require, expect, word, integer, number, result
from engine_api.builder.model import declare_model


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "model":
        expect(n == 4 or n == 6, "expected model basic -ndm <ndm> ?-ndf <ndf>?")
        expect(
            word(w, 2) == "-ndm" and (n == 4 or word(w, 4) == "-ndf"),
            "expected model basic -ndm <ndm> ?-ndf <ndf>?",
        )
        require(
            word(w, 1) in ["basic", "Basic", "BasicBuilder", "basicBuilder"],
            "model builder " + word(w, 1),
        )
        var dimension = integer(interp, w, 3)
        require(1 <= dimension <= 3, "model dimension " + String(dimension))
        var dofs = integer(interp, w, 5) if n == 6 else 0
        if dofs == 0:
            dofs = dimension * (dimension + 1) // 2
        expect(dofs > 0, "model requires positive ndf")
        declare_model(s, dimension, dofs)
    elif command == "getNDM":
        expect(n == 1, "expected getNDM")
        if s.dimension > 0:
            result(interp, String(s.dimension))
    elif command == "wipe":
        expect(n == 1 or (n == 2 and word(w, 1).lower() == "all"), "expected wipe ?all?")
        if s.analysis_state.steps == 0:
            s = CaseBuilder()
            in_pattern = False
    elif command == "puts":
        require(n == 2 or (n == 3 and (word(w, 1) == "stdout" or word(w, 1) == "stderr")))
    elif command == "print":
        # Batch conversion records print commands as metadata. The solver ignores it.
        pass
