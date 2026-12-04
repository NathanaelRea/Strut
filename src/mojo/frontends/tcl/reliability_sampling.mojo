from std.ffi import external_call
from std.math import isnan, sqrt
from std.pathlib import Path
from frontends.opensees.args import expect
from frontends.opensees.commands.form import SecantSettings, _dot, _project_to_surface
from frontends.opensees.commands.fosm import _format
from frontends.opensees.commands.log_file import write_diagnostic
from frontends.opensees.commands.random_variables import (
    RandomVariable,
    ReliabilityTransformation,
    _normal_quantile,
)
from .arguments import Raw, TclArgs, eval, result_string
from .fosm import TclFosmHost


def _ordered_tags(variables: Dict[Int, RandomVariable]) raises -> List[Int]:
    var tags = List[Int](length=len(variables), fill=0)
    for tag in variables.keys():
        tags[variables[tag].index] = tag
    return tags^


def _normal_point(
    variables: Dict[Int, RandomVariable],
    tags: List[Int],
    transformation: ReliabilityTransformation,
    standard: List[Float64],
) raises -> List[Float64]:
    var actual: List[Float64] = []
    var correlated = len(transformation.cholesky) != 0
    if correlated:
        expect(
            len(transformation.cholesky) == len(tags),
            "changed probability transformation dimension",
        )
    for i in range(len(tags)):
        var coordinate = standard[i]
        if correlated:
            coordinate = 0.0
            for j in range(i + 1):
                coordinate += transformation.cholesky[i][j] * standard[j]
        actual.append(variables[tags[i]].from_standard_normal(coordinate, nataf=correlated))
    return actual^


def run_monte_carlo_response(
    interp: Raw,
    args: TclArgs,
    variables: Dict[Int, RandomVariable],
    transformation: ReliabilityTransformation,
) raises:
    expect(args.count() >= 4, "Monte Carlo response analysis requires options")
    expect(
        transformation.count >= 0,
        "Monte Carlo response analysis requires probability transformation",
    )
    var samples = 1000
    var seed = 1
    var print_flag = 0
    var output = String()
    var callback = String()
    var i = 1
    while i < args.count():
        var option = args.word(i)
        i += 1
        if option in ["-maxNum", "-maxnum"]:
            expect(i < args.count(), option + " expects a value")
            samples = args.integer(i)
        elif option in ["-print", "-printFlag"]:
            expect(i < args.count(), option + " expects a value")
            print_flag = args.integer(i)
        elif option in ["-outPutFile", "-outputfile"]:
            expect(i < args.count(), option + " expects a filename")
            output = args.word(i)
        elif option in ["-tclFileToRun", "-TclFileToRun"]:
            expect(i < args.count(), option + " expects a filename")
            callback = args.word(i)
        elif option == "-seed":
            expect(i < args.count(), option + " expects a value")
            seed = args.integer(i)
        else:
            write_diagnostic("warning: unknown command: " + option + "\n")
            continue
        i += 1
    expect(output != "", "Monte Carlo response analysis requires an output file")
    var sample = 0
    var resume = False
    var restart = Path("_restart.tmp")
    if print_flag == 2 and restart.exists():
        var fields = restart.read_text().split()
        if len(fields) > 0:
            seed = Int(String(fields[0]))
        if len(fields) > 1:
            sample = Int(String(fields[1]))
        resume = True
    if not resume and seed != 0:
        external_call["srand", NoneType](UInt32(seed))
    var tags = _ordered_tags(variables)
    var standard = List[Float64](length=len(tags), fill=0.0)
    write_diagnostic("Monte Carlo Response Analysis is running ... \n")
    with open(output, "w") as stream:
        while sample < samples:
            if print_flag in [1, 2]:
                write_diagnostic(String("Sample #", sample, ":\n"))
            for j in range(len(tags)):
                seed = Int(external_call["rand", Int32]())
                var probability = Float64(seed) / 2147483647.0
                if probability == 0.0:
                    probability = 1.0e-7
                elif probability == 1.0:
                    probability = 1.0 - 1.0e-7
                standard[j] = _normal_quantile(probability)
            var physical = _normal_point(variables, tags, transformation, standard)
            for value in physical:
                stream.write(_format(value, "%.15g", 0) + "\n")
            if callback != "":
                _ = eval(interp, "reset")
                _ = eval(interp, "wipeAnalysis")
                var file = callback.as_c_string_span()
                if external_call["Tcl_EvalFile", Int32](interp, file.ptr()) != 0:
                    raise Error(result_string(interp))
            sample += 1
            if print_flag == 2:
                restart.write_text(String(seed, "\n", sample, "\n"))
    write_diagnostic("\nSimulation Analysis completed.\n")


@fieldwise_init
struct VisualizationAxis(ImplicitlyCopyable):
    var coordinate: Int
    var low: Float64
    var high: Float64
    var points: Int

    def value(self, index: Int) -> Float64:
        return self.low + Float64(index) * ((self.high - self.low) / Float64(self.points - 1))


def _axis(args: TclArgs, offset: Int, dimension: Int) raises -> VisualizationAxis:
    expect(
        offset + 3 < args.count(), "visualization axis requires an index, bounds and point count"
    )
    var coordinate = args.integer(offset) - 1
    expect(0 <= coordinate < dimension, "visualization axis index is out of range")
    return VisualizationAxis(
        coordinate, args.number(offset + 1), args.number(offset + 2), args.integer(offset + 3)
    )


def _point_file(path: String, dimension: Int) raises -> List[List[Float64]]:
    var data = Path(path).read_text().split()
    expect(
        len(data) > 0 and len(data) % dimension == 0,
        "visualization file must contain complete coordinate vectors",
    )
    var points: List[List[Float64]] = []
    for offset in range(0, len(data), dimension):
        var coordinates: List[Float64] = []
        for i in range(dimension):
            coordinates.append(Float64(String(data[offset + i])))
        points.append(coordinates^)
    return points^


def run_gfun_visualization(
    interp: Raw,
    args: TclArgs,
    variables: Dict[Int, RandomVariable],
    transformation: ReliabilityTransformation,
    var expression: String,
    var evaluator_script: String,
    root_finding: Optional[SecantSettings],
) raises:
    expect(args.count() >= 2, "visualization requires an output file")
    expect(transformation.count >= 0, "visualization requires probability transformation")
    var dimension = len(variables)
    expect(dimension > 0, "visualization requires random variables")
    var tags = _ordered_tags(variables)
    var space = String()
    var form = String()
    var first: Optional[VisualizationAxis] = None
    var second: Optional[VisualizationAxis] = None
    var line_points: List[List[Float64]] = []
    var line_count = 0
    var direction = List[Float64]()
    var i = 2
    while i < args.count():
        var option = args.word(i)
        i += 1
        expect(i < args.count(), option + " requires a value")
        if option == "-space":
            space = args.word(i).lower()
            i += 1
        elif option == "-funSurf":
            form = args.word(i)
            i += 1
        elif option == "-coords1":
            first = _axis(args, i, dimension)
            second = None
            line_points.clear()
            i += 4
        elif option == "-coords2":
            first = _axis(args, i, dimension)
            second = _axis(args, i + 4, dimension)
            line_points.clear()
            i += 8
        elif option == "-file":
            expect(
                i + 1 < args.count(), "visualization file requires a filename and line point count"
            )
            line_points = _point_file(args.word(i), dimension)
            line_count = args.integer(i + 1)
            first = None
            second = None
            i += 2
        elif option == "-dir":
            expect(i + 1 < args.count(), "visualization direction requires a type and value")
            var kind = args.word(i)
            if kind == "rv":
                var coordinate = args.integer(i + 1) - 1
                expect(0 <= coordinate < dimension, "visualization direction index is out of range")
                direction = List[Float64](length=dimension, fill=0.0)
                direction[coordinate] = 1.0
            else:
                expect(kind == "file", "unknown visualization direction type")
                var vectors = _point_file(args.word(i + 1), dimension)
                expect(len(vectors) == 1, "visualization direction file requires one vector")
                direction = vectors[0].copy()
            i += 2
        elif option == "-convResults" or option == "-zeroFindingAlgorithm":
            raise Error("unsupported visualization option " + option)
        else:
            raise Error("unknown visualization option " + option)
    expect(
        space in ["x", "y"] and form in ["function", "surface"],
        "visualization requires a space and function or surface",
    )
    expect(first or len(line_points) > 0, "visualization requires axes or an input file")
    var surface = form == "surface"
    var secant = SecantSettings(0, 0.0, 0.0)
    var signed_component = 0
    if surface:
        expect(
            root_finding and len(direction) == dimension,
            "surface visualization requires Secant and a direction",
        )
        secant = root_finding.value()
        var norm = sqrt(_dot(direction, direction))
        expect(norm > 0.0, "surface visualization direction is zero")
        while direction[signed_component] == 0.0:
            signed_component += 1
        if space == "x":
            var largest = 0.0
            var deviation = 0.0
            for j in range(dimension):
                var stdv = variables[tags[j]].stdv()
                var ratio = direction[j] / (norm * stdv)
                if ratio > largest:
                    largest = ratio
                    deviation = stdv
            expect(largest > 0.0, "physical-space surface direction requires a positive component")
            secant.max_step *= deviation

    var rows = first.value().points if first else len(line_points) - 1
    var columns = second.value().points if second else (1 if first else line_count)
    var host = TclFosmHost(interp, evaluator_script^)
    if expression == "":
        expression = "-1"
    var counter = 0
    write_diagnostic("Visualization Analysis is running ... \n")
    with open(args.word(1), "w") as stream:
        for row in range(rows):
            for column in range(columns):
                counter += 1
                write_diagnostic(String(counter, " "))
                var point = List[Float64](length=dimension, fill=0.0)
                if first:
                    var axis = first.value()
                    point[axis.coordinate] = axis.value(row)
                    if second:
                        axis = second.value()
                        point[axis.coordinate] = axis.value(column)
                else:
                    var fraction = Float64(column) / Float64(columns - 1)
                    for j in range(dimension):
                        point[j] = (
                            line_points[row][j]
                            + (line_points[row + 1][j] - line_points[row][j]) * fraction
                        )
                var value = -1.0
                try:
                    # The reference does not copy the grid point into evaluator parameters.
                    host.run_evaluator_preserving_namespace()
                    value = host.evaluate(expression)
                except:
                    pass
                if surface:
                    var evaluations = 0
                    var projected = _project_to_surface(
                        host, expression, value, direction, point.copy(), secant, evaluations
                    )
                    var multiplier = (
                        projected[signed_component] - point[signed_component]
                    ) / direction[signed_component]
                    for j in range(dimension):
                        projected[j] -= point[j]
                    value = multiplier / abs(multiplier) * sqrt(_dot(projected, projected))
                stream.write(("-nan" if isnan(value) else _format(value, "%.6g", 0)) + " ")
            stream.write("\n")
    write_diagnostic("\nGFunVisualizationAnalysis completed.\n")
