from solver.frequency_damping import (
    DampingFilter,
    uniform_damping_filters,
    user_defined_damping_filters,
)
from ..reply import Reply
from engine_api.case_builder import CaseBuilder
from engine_api.builder.damping import (
    add_damping,
    add_damping_region,
    set_rayleigh,
    set_element_rayleigh,
)
from solver.run_case.input_types import DampingInput
from ..args import CommandArgs, expect, require


def handle[A: CommandArgs](mut s: CaseBuilder, command: String, args: A) raises -> Reply:
    var n = args.count()
    if command == "damping":
        expect(n >= 2, "damping expects a type")
        var kind = args.word(1)
        require(
            kind in ["SecStif", "SecStiff", "URDbeta", "Uniform", "URD"], "damping type " + kind
        )
        expect(n >= 4, "damping expects tag and parameters")
        var definition = DampingInput()
        definition.type = "SecStif" if kind == "SecStiff" else kind.copy()
        definition.tag = args.integer(2)
        var first_option = 4
        var curve: List[DampingFilter] = []
        var tolerance = 0.05
        var iterations = 100
        var print_fit = False
        if kind in ["URDbeta", "URD"]:
            var count = args.integer(3)
            expect(
                count >= 2 and count <= (n - 4) // 2,
                kind + " requires at least two frequency pairs",
            )
            for j in range(count):
                var frequency = args.number(4 + 2 * j)
                var beta = args.number(5 + 2 * j)
                if kind == "URDbeta":
                    definition.filters.append(DampingFilter(6.28318530718 * frequency, beta))
                else:
                    curve.append(DampingFilter(frequency, beta))
            first_option += 2 * count
        elif kind == "Uniform":
            expect(n >= 6, "Uniform damping expects tag, ratio and two frequencies")
            definition.filters = uniform_damping_filters(
                args.number(3), args.number(4), args.number(5)
            )
            first_option = 6
        else:
            definition.beta = args.number(3)
        var i = first_option
        while i < n:
            var option = args.word(i)
            if kind == "URD" and option in ["-prttag", "-print"]:
                print_fit = True
                i += 1
                continue
            expect(i + 1 < n, kind + " damping option value is required")

            if option in ["-activateTime", "-ActivateTime"]:
                definition.activate_time = args.number(i + 1)
            elif option in ["-deactivateTime", "-DeactivateTime"]:
                definition.deactivate_time = args.number(i + 1)
            elif option in ["-fact", "-factor"]:
                definition.factor_ts_tag = args.integer(i + 1)
            elif kind == "URD" and option in ["-tol", "-tolerence"]:
                tolerance = args.number(i + 1)
            elif kind == "URD" and option in ["-iter", "-maxiter"]:
                iterations = args.integer(i + 1)
            else:
                require(False, kind + " damping option " + option)
            i += 2
        if kind == "URD":
            definition.filters = user_defined_damping_filters(
                curve^, tolerance, iterations, print_fit
            )
        add_damping(s, definition^)
        return Reply()
    if command in ["setElementRayleighDampingFactors", "setElementRayleighFactors"]:
        expect(n >= 6, command + " expects an element tag and four coefficients")
        set_element_rayleigh(
            s,
            args.integer(1),
            SIMD[DType.float64, 4](args.number(2), args.number(3), args.number(4), args.number(5)),
        )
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
