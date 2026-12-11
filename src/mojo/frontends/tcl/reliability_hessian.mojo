from std.math import sqrt
from std.pathlib import Path
from frontends.opensees.args import expect
from frontends.opensees.commands.form import FormResult, _dot, _transform_tangent, _factor_row
from frontends.opensees.commands.log_file import write_diagnostic
from frontends.opensees.commands.random_variables import RandomVariable, ReliabilityTransformation
from solver.eigen import jacobi_symmetric_eigen
from .arguments import TclArgs
from .fosm import TclFosmHost, _tcl_eval


def configure_hessian(args: TclArgs) raises:
    expect(args.count() >= 2 and args.count() <= 5, "expected FiniteDifference Hessian options")
    expect(args.word(1) == "FiniteDifference", "unsupported Hessian evaluator")
    var i = 2
    var extras = 2 if args.count() == 5 else (1 if args.count() > 2 else 0)
    for _ in range(extras):
        expect(i < args.count(), "missing FiniteDifference Hessian option")
        var option = args.word(i)
        i += 1
        if option == "-pert":
            expect(i < args.count(), "-pert requires a number")
            _ = args.number(i)
            i += 1
        else:
            expect(option == "-check", "unknown FiniteDifference Hessian option")


def write_standalone_hessian(args: TclArgs, dimension: Int) raises:
    var destination = String("HessianByFDM.out")
    var point = String("theDesignPoint.out")
    var finite_differences = False
    var i = 1
    while i < args.count():
        var option = args.word(i)
        i += 1
        if option in ["-FDM", "-FFD"]:
            finite_differences = True
            continue
        if option in [
            "-file",
            "-File",
            "-designPoint",
            "-designpoint",
            "-perturbation",
            "-perturbationTolerance",
        ]:
            expect(i < args.count(), option + " requires a value")
            if option in ["-file", "-File"]:
                destination = args.word(i)
            elif option in ["-designPoint", "-designpoint"]:
                point = args.word(i)
            else:
                _ = args.number(i)
            i += 1
        else:
            write_diagnostic("unknown command: " + option + "\n")
    with open(destination, "w") as stream:
        expect(Path(point).is_file(), "cannot open Hessian design-point file " + point)
        if finite_differences:
            for _ in range(dimension):
                stream.write("\n")


def _evaluate(mut host: TclFosmHost, expression: String) raises -> Float64:
    host.run_evaluator()
    return host.evaluate(expression)


def _hessian(
    mut host: TclFosmHost,
    expression: String,
    parameters: List[Int],
    steps: List[Float64],
) raises -> List[List[Float64]]:
    var n = len(parameters)
    var hessian = List[List[Float64]](length=n, fill=List[Float64](length=n, fill=0.0))
    var original: List[Float64] = []
    var forward: List[Float64] = []
    for parameter in parameters:
        var value = _tcl_eval(host.interp, String("getParamValue ", parameter))
        original.append(Float64(String(value.strip())))
    var base = _evaluate(host, expression)
    for i in range(n):
        var hi = steps[i]
        var plus: Float64
        var minus: Float64
        try:
            host.set_parameter(parameters[i], original[i] + hi)
            plus = _evaluate(host, expression)
            host.set_parameter(parameters[i], original[i] - hi)
            minus = _evaluate(host, expression)
        finally:
            host.set_parameter(parameters[i], original[i])
        forward.append(plus)
        hessian[i][i] = (plus - 2.0 * base + minus) / hi / hi
        for j in range(i):
            var both: Float64
            try:
                host.set_parameter(parameters[j], original[j] + steps[j])
                host.set_parameter(parameters[i], original[i] + hi)
                both = _evaluate(host, expression)
            finally:
                host.set_parameter(parameters[j], original[j])
                host.set_parameter(parameters[i], original[i])
            var entry = (both - forward[j] - forward[i] + base) / hi / steps[j]
            hessian[i][j] = entry
            hessian[j][i] = entry
    return hessian^


def fit_curvatures(
    mut host: TclFosmHost,
    variables: Dict[Int, RandomVariable],
    bindings: Dict[Int, Int],
    transformation: ReliabilityTransformation,
    results: List[FormResult],
) raises -> Dict[Int, List[Float64]]:
    var n = len(variables)
    expect(n >= 2, "curvature fitting requires at least two variables")
    ref factor = transformation.cholesky
    var tags = List[Int](length=n, fill=0)
    for tag in variables.keys():
        tags[variables[tag].index] = tag
    var parameters: List[Int] = []
    var steps: List[Float64] = []
    for tag in tags:
        expect(tag in bindings, "curvature fitting requires parameter bindings")
        parameters.append(bindings[tag])
        steps.append(0.001 * variables[tag].stdv())
    var fitted = Dict[Int, List[Float64]]()
    for result in results:
        expect(
            len(result.x) == n and result.tag in transformation.limit_states,
            "rerun FORM before fitting curvatures",
        )
        for i in range(n):
            host.set_parameter(parameters[i], result.x[i])
        var hessian = _hessian(
            host, transformation.limit_states[result.tag].expression, parameters, steps
        )
        var jacobian = List[List[Float64]](length=n, fill=List[Float64](length=n, fill=0.0))
        var z = result.u.copy()
        for k in range(n):
            ref rv = variables[tags[k]]
            z[k] = _factor_row(factor, result.u, k)
            var tangent = _transform_tangent(rv, result.x[k], rv.to_standard_normal(result.x[k]))
            for i in range(k + 1):
                var coefficient = factor[k][i] if len(factor) else Float64(i == k)
                jacobian[k][i] = tangent * coefficient
        var hess_x = hessian.copy()
        var delta = 1.0 / 2000.0
        for i in range(n):
            for j in range(i + 1):
                var value = 0.0
                for k in range(n):
                    for m in range(n):
                        value += jacobian[k][i] * hess_x[k][m] * jacobian[m][j]
                    if k < i:
                        continue
                    var di = delta * (factor[k][i] if len(factor) else Float64(k == i))
                    var dj = delta * (factor[k][j] if len(factor) else Float64(k == j))
                    if di == 0.0 or dj == 0.0:
                        continue
                    ref rv = variables[tags[k]]
                    var first = rv.from_standard_normal(z[k] + di, nataf=len(factor) != 0)
                    var second = rv.from_standard_normal(z[k] + dj, nataf=len(factor) != 0)
                    var both = rv.from_standard_normal(z[k] + di + dj, nataf=len(factor) != 0)
                    value += (
                        (result.x[k] - first - second + both) * result.gradient[k] / delta / delta
                    )
                hessian[i][j] = value
                hessian[j][i] = value

        # The reference builds the orthonormal basis by rows, then uses its columns.
        var basis = List[List[Float64]](length=n, fill=List[Float64](length=n, fill=0.0))
        basis[n - 1] = result.alpha.copy()
        for i in range(n - 2, -1, -1):
            var projections = List[Float64](length=n, fill=0.0)
            for j in range(i + 1, n):
                projections[j] = basis[j][i] / _dot(basis[j], basis[j])
            # Match the summation order for the coordinate rows, which can be
            # nearly dependent when the last variable has zero sensitivity.
            for k in range(n):
                var sum = 0.0
                for j in range(i + 1, n):
                    sum += projections[j] * basis[j][k]
                basis[i][k] = Float64(i == k) - sum
        for i in range(n):
            var norm = sqrt(_dot(basis[i], basis[i]))
            for j in range(n):
                basis[i][j] /= norm

        var reduced = List[List[Float64]](length=n - 1, fill=List[Float64](length=n - 1, fill=0.0))
        for i in range(n - 1):
            for k in range(n):
                var product = 0.0
                for l in range(n):
                    product += basis[l][i] * hessian[l][k]
                for j in range(n - 1):
                    reduced[i][j] += product * basis[k][j] / result.gradient_norm
        var curvatures: List[Float64] = []
        var axes: List[List[Float64]] = []
        jacobi_symmetric_eigen(reduced, curvatures, axes, max(100, 16 * n * n))
        fitted[result.tag] = curvatures^
    return fitted^
