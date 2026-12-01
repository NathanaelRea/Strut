from engine_api.case_builder import CaseBuilder
from engine_api.builder.damping import add_damping, add_damping_region, set_rayleigh
from solver.run_case.input_types import DampingInput
from frontends.tcl.arguments import Raw, Words, expect, integer, number, require, word


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "damping":
        expect(n >= 2, "damping expects a type")
        var kind = word(w, 1)
        require(kind in ["SecStif", "SecStiff"], "damping type " + kind)
        expect(n >= 4, "damping SecStif expects tag and beta")
        require(n % 2 == 0, "SecStif damping option form")
        var definition = DampingInput()
        definition.type = "SecStif"
        definition.tag = integer(interp, w, 2)
        definition.beta = number(interp, w, 3)
        for i in range(4, n, 2):
            var option = word(w, i)
            if option in ["-activateTime", "-ActivateTime"]:
                definition.activate_time = number(interp, w, i + 1)
            elif option in ["-deactivateTime", "-DeactivateTime"]:
                definition.deactivate_time = number(interp, w, i + 1)
            elif option in ["-fact", "-factor"]:
                definition.factor_ts_tag = integer(interp, w, i + 1)
            else:
                require(False, "SecStif damping option " + option)
        add_damping(s, definition^)
        return
    if command == "rayleigh":
        expect(n >= 5, "rayleigh expects four coefficients")
        require(n == 5, "rayleigh trailing options")
        set_rayleigh(
            s,
            number(interp, w, 1),
            number(interp, w, 2),
            number(interp, w, 3),
            number(interp, w, 4),
        )
        return

    expect(n >= 2, "region tag is required")
    var tag = integer(interp, w, 1)
    var nodes: List[Int] = []
    var elements: List[Int] = []
    var node_only = False
    var element_only = False
    var coefficients: Tuple[Float64, Float64, Float64, Float64] = (0.0, 0.0, 0.0, 0.0)
    var i = 2
    while i < n:
        var option = word(w, i)
        i += 1
        if option == "-rayleigh":
            expect(i + 4 <= n, "region -rayleigh expects four coefficients")
            coefficients = (
                number(interp, w, i),
                number(interp, w, i + 1),
                number(interp, w, i + 2),
                number(interp, w, i + 3),
            )
            i += 4
        elif option in ["-node", "-nodeOnly", "-nodeRange", "-nodeOnlyRange"]:
            node_only = node_only or "Only" in option
            _selection(nodes, i, n, w, option.endswith("Range"))
        elif option in ["-ele", "-eleOnly", "-eleRange", "-eleOnlyRange"]:
            element_only = element_only or "Only" in option
            _selection(elements, i, n, w, option.endswith("Range"))
    add_damping_region(s, tag, nodes, elements, node_only, element_only, coefficients)


def _selection(mut selected: List[Int], mut i: Int, n: Int, w: Words, is_range: Bool) raises:
    if is_range:
        expect(i + 2 <= n, "region range expects two tags")
        var first = Int(word(w, i))
        var last = Int(word(w, i + 1))
        for tag in range(min(first, last), max(first, last) + 1):
            selected.append(tag)
        i += 2
        return
    while i < n:
        try:
            selected.append(Int(word(w, i)))
        except:
            break
        i += 1
