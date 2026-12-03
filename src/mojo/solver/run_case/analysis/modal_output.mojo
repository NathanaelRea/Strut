from std.math import abs
from solver.run_case.analysis_context import AnalysisModel
from solver.assembly.context import AssemblyState


@fieldwise_init
struct ModalElementMass(Movable):
    var dofs: List[Int]
    var matrix: List[Float64]


def append_hrz_mass(
    mass: ModalElementMass,
    model: AnalysisModel,
    width: Int,
    mut diagonal: List[Float64],
):
    var n = len(mass.dofs)
    var stride = model.assembly.ndf
    var row_total = List[Float64](length=width, fill=0.0)
    var row_diagonal = row_total.copy()
    for i in range(n):
        var component = mass.dofs[i] % stride
        if component >= width:
            continue
        row_diagonal[component] += mass.matrix[i * n + i]
        for j in range(n):
            row_total[component] += mass.matrix[i * n + j]
    for i in range(n):
        var dof = mass.dofs[i]
        var component = dof % stride
        if component < width and row_diagonal[component] != 0.0:
            diagonal[dof] += mass.matrix[i * n + i] * row_total[component] / row_diagonal[component]


def modal_width(dimension: Int) -> Int:
    return 1 if dimension == 1 else 3 if dimension == 2 else 6


def modal_factor_data(
    model: AnalysisModel,
    assembly: AssemblyState,
    dimension: Int,
    eigenvalues: List[Float64],
    modes: List[List[Float64]],
    normalize: Bool,
) raises -> List[Float64]:
    ref cache = assembly.shell_cache
    var consistent: List[ModalElementMass] = []
    for mass_index in range(len(cache.frame_masses)):
        ref mass = cache.frame_masses[mass_index]
        consistent.append(ModalElementMass(mass.dofs.copy(), mass.matrix.copy()))
    for i in range(len(cache.continuum.entries)):
        ref entry = cache.continuum.entries[i]
        if len(entry.element.mass) != 0:
            consistent.append(ModalElementMass(entry.dofs.copy(), entry.element.mass.copy()))
    for mass_index in range(len(cache.shell.masses)):
        ref mass = cache.shell.masses[mass_index]
        var dofs: List[Int] = []
        var count = 3 * mass.node_count
        var matrix = List[Float64](length=count * count, fill=0.0)
        for i in range(mass.node_count):
            for d in range(3):
                dofs.append(mass.node_dof(i) + d)
            for j in range(mass.node_count):
                var weight = mass.weight(i, j)
                for d in range(3):
                    if mass.translation_metric:
                        for e in range(3):
                            matrix[(3 * i + d) * count + 3 * j + e] = (
                                weight * mass.translation_metric.value()[3 * d + e]
                            )
                    else:
                        matrix[(3 * i + d) * count + 3 * j + d] = weight
        consistent.append(ModalElementMass(dofs^, matrix^))
    if len(eigenvalues) == 0 or len(modes) != len(eigenvalues):
        raise Error("modalProperties requires eigenvalues and mode shapes")
    var width = modal_width(dimension)
    var stride = model.assembly.ndf
    var lumped = model.M_total.copy()
    for mass_index in range(len(consistent)):
        ref mass = consistent[mass_index]
        append_hrz_mass(mass, model, width, lumped)
    var total = List[Float64](length=width, fill=0.0)
    var free = total.copy()
    var center = List[Float64](length=dimension, fill=0.0)
    var center_geometry = center.copy()
    var center_count = center.copy()

    for node in range(model.assembly.node_count):
        var coords = [
            model.assembly.node_x[node],
            model.assembly.node_y[node],
            model.assembly.node_z[node],
        ]
        var count = min(width, model.assembly.typed_nodes[node].ndf)
        for j in range(count):
            var index = node * stride + j
            var mass = lumped[index]
            total[j] += mass
            if model.constrained[index] and not model.mpc_slave_dof[index]:
                continue
            free[j] += mass
            if j < dimension:
                center[j] += coords[j] * mass
                center_geometry[j] += coords[j]
                center_count[j] += 1.0
    for j in range(dimension):
        if free[j] > 0.0:
            center[j] /= free[j]
        elif center_count[j] > 0.0:
            center[j] = center_geometry[j] / center_count[j]
    for node in range(model.assembly.node_count):
        var translation = List[Float64](length=3, fill=0.0)
        var free_translation = translation.copy()
        var dx = List[Float64](length=3, fill=0.0)
        var coords = [
            model.assembly.node_x[node],
            model.assembly.node_y[node],
            model.assembly.node_z[node],
        ]
        var count = min(width, model.assembly.typed_nodes[node].ndf)
        for j in range(min(dimension, count)):
            var index = node * stride + j
            dx[j] = coords[j] - center[j]
            translation[j] = lumped[index]
            if not model.constrained[index] or model.mpc_slave_dof[index]:
                free_translation[j] = translation[j]
        if dimension >= 2:
            for axis in range(2 if dimension == 2 else 0, 3):
                var i = (axis + 1) % 3
                var j = (axis + 2) % 3
                var component = 2 if dimension == 2 else axis + 3
                total[component] += dx[i] * dx[i] * translation[j] + dx[j] * dx[j] * translation[i]
                free[component] += (
                    dx[i] * dx[i] * free_translation[j] + dx[j] * dx[j] * free_translation[i]
                )

    var result: List[Float64] = [Float64(dimension), Float64(width), Float64(len(modes))]
    for value in total:
        result.append(value)
    for value in free:
        result.append(value)
    for value in center:
        result.append(value)
    for mode_index in range(len(modes)):
        ref mode = modes[mode_index]
        var normalization = 1.0
        if normalize:
            var max_abs = 0.0
            for x in mode:
                max_abs = max(max_abs, abs(x))
            normalization = 1.0e200 if max_abs == 0.0 else 1.0 / max_abs
        var weighted_mode = List[Float64](length=model.total_dofs, fill=0.0)
        for i in range(model.total_dofs):
            if not model.constrained[i] or model.mpc_slave_dof[i]:
                weighted_mode[i] = model.M_total[i] * normalization * mode[i]
        for mass_index in range(len(consistent)):
            ref mass = consistent[mass_index]
            var count = len(mass.dofs)
            for i in range(count):
                var row = mass.dofs[i]
                if row % stride >= width or (
                    model.constrained[row] and not model.mpc_slave_dof[row]
                ):
                    continue
                for j in range(count):
                    var col = mass.dofs[j]
                    if col % stride < width and (
                        not model.constrained[col] or model.mpc_slave_dof[col]
                    ):
                        weighted_mode[col] += normalization * mode[row] * mass.matrix[i * count + j]
        var generalized = 0.0
        var participation = List[Float64](length=width, fill=0.0)
        for node in range(model.assembly.node_count):
            var mv = List[Float64](length=3, fill=0.0)
            var count = min(width, model.assembly.typed_nodes[node].ndf)
            for j in range(count):
                var index = node * stride + j
                var x = normalization * mode[index]
                var weighted = weighted_mode[index]
                generalized += weighted * x
                participation[j] += weighted
                if j < dimension:
                    mv[j] = weighted
            if dimension >= 2:
                var x = model.assembly.node_x[node] - center[0]
                var y = model.assembly.node_y[node] - center[1]
                participation[width - 1] += x * mv[1] - y * mv[0]
                if dimension == 3:
                    var z = model.assembly.node_z[node] - center[2]
                    participation[3] += y * mv[2] - z * mv[1]
                    participation[4] += z * mv[0] - x * mv[2]
        var inverse = 1.0e200 if generalized == 0.0 else 1.0 / generalized
        result.append(eigenvalues[mode_index])
        result.append(normalization)
        for value in participation:
            result.append(value * inverse)
        for value in participation:
            result.append(value * value * inverse)
    return result^
