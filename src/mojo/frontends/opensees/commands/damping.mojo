from ..reply import Reply
from engine_api.case_builder import CaseBuilder
from engine_api.builder.damping import add_damping, add_damping_region, set_rayleigh
from solver.run_case.input_types import DampingInput
from ..args import CommandArgs, expect, require


def handle[A: CommandArgs](mut s: CaseBuilder, command: String, args: A) raises -> Reply:
    var n = args.count()
    if command == "damping":
        expect(n >= 2, "damping expects a type")
        var kind = args.word(1)
        require(kind in ["SecStif", "SecStiff"], "damping type " + kind)
        expect(n >= 4, "damping SecStif expects tag and beta")
        require(n % 2 == 0, "SecStif damping option form")
        var definition = DampingInput()
        definition.type = "SecStif"
        definition.tag = args.integer(2)
        definition.beta = args.number(3)
        for i in range(4, n, 2):
            var option = args.word(i)
            if option in ["-activateTime", "-ActivateTime"]:
                definition.activate_time = args.number(i + 1)
            elif option in ["-deactivateTime", "-DeactivateTime"]:
                definition.deactivate_time = args.number(i + 1)
            elif option in ["-fact", "-factor"]:
                definition.factor_ts_tag = args.integer(i + 1)
            else:
                require(False, "SecStif damping option " + option)
        add_damping(s, definition^)
        return Reply()
    if command == "rayleigh":
        expect(n >= 5, "rayleigh expects four coefficients")
        require(n == 5, "rayleigh trailing options")
        set_rayleigh(
            s,
            args.number(1),
            args.number(2),
            args.number(3),
            args.number(4),
        )
        return Reply()

    expect(n >= 2, "region tag is required")
    var tag = args.integer(1)
    var nodes: List[Int] = []
    var elements: List[Int] = []
    var node_only = False
    var element_only = False
    var coefficients: Tuple[Float64, Float64, Float64, Float64] = (0.0, 0.0, 0.0, 0.0)
    var i = 2
    while i < n:
        var option = args.word(i)
        i += 1
        if option == "-rayleigh":
            expect(i + 4 <= n, "region -rayleigh expects four coefficients")
            coefficients = (
                args.number(i),
                args.number(i + 1),
                args.number(i + 2),
                args.number(i + 3),
            )
            i += 4
        elif option in ["-node", "-nodeOnly", "-nodeRange", "-nodeOnlyRange"]:
            node_only = node_only or "Only" in option
            _selection(nodes, i, n, args, option.endswith("Range"))
        elif option in ["-ele", "-eleOnly", "-eleRange", "-eleOnlyRange"]:
            element_only = element_only or "Only" in option
            _selection(elements, i, n, args, option.endswith("Range"))
    add_damping_region(s, tag, nodes, elements, node_only, element_only, coefficients)
    return Reply()


def _selection[
    A: CommandArgs
](mut selected: List[Int], mut i: Int, n: Int, args: A, is_range: Bool) raises:
    if is_range:
        expect(i + 2 <= n, "region range expects two tags")
        var first = args.integer_token(i)
        var last = args.integer_token(i + 1)
        for tag in range(min(first, last), max(first, last) + 1):
            selected.append(tag)
        i += 2
        return
    while i < n:
        try:
            selected.append(args.integer_token(i))
        except:
            break
        i += 1
