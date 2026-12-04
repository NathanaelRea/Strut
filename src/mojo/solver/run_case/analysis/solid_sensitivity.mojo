from dense_linalg import gaussian_elimination
from solver.run_case.analysis.beam_sensitivity import add_elastic_beam_force_derivative
from solver.assembly.context import AssemblyState
from solver.assembly.stiffness_internal import assemble_global_stiffness_typed
from solver.run_case.analysis_context import AnalysisModel
from solver.run_case.helpers import (
    _collapse_matrix_by_mpc,
    _collapse_vector_by_mpc,
    _enforce_mpc_values,
)


def add_elastic_brick_force_derivative(
    model: AnalysisModel,
    state: AssemblyState,
    u: List[Float64],
    element: Int,
    parameter: String,
    mut force: List[Float64],
) -> Bool:
    if element < 0 or element >= len(model.assembly.elem_id_to_index):
        return False
    var index = model.assembly.elem_id_to_index[element]
    if index < 0 or model.assembly.typed_elements[index].type != "bbarBrickWithSensitivity":
        return False
    var entry_index = state.shell_cache.continuum.index_by_element[index]
    ref entry = state.shell_cache.continuum.entries[entry_index]
    ref definition = model.assembly.typed_materials_by_id[
        model.assembly.typed_elements[index].material
    ]
    if definition.type != "ElasticIsotropic" or parameter not in ["E", "nu", "v"]:
        return False

    var local = entry.gather(u)
    var (E, nu) = entry.element.isotropic_elastic_parameters()
    var shear_twice = E / (1.0 + nu)
    var d_two_mu = 1.0 / (1.0 + nu)
    var d_lambda = d_two_mu * nu / (1.0 - 2.0 * nu)
    if parameter != "E":
        d_two_mu = -shear_twice / (1.0 + nu)
        var denom = 1.0 - 2.0 * nu
        d_lambda = shear_twice / (denom * denom) + d_two_mu * nu / denom
    for p in range(len(entry.element.strains)):
        ref B = entry.element.strains[p]
        var strain = SIMD[DType.float64, 8](0.0)
        for k in range(6):
            for a in range(24):
                strain[k] += B[k * 24 + a] * local[a]
        var trace = strain[0] + strain[1] + strain[2]
        for a in range(24):
            var value = 0.0
            for k in range(3):
                value += B[k * 24 + a] * (d_two_mu * strain[k] + d_lambda * trace)
                value += B[(k + 3) * 24 + a] * (0.5 * d_two_mu * strain[k + 3])
            force[entry.dofs[a]] -= entry.element.weights[p] * value

    return True


def elastic_element_displacement_sensitivity(
    model: AnalysisModel,
    mut state: AssemblyState,
    u: List[Float64],
    targets: String,
) raises -> List[Float64]:
    var force = List[Float64](length=model.total_dofs, fill=0.0)
    var applied = False
    for target in targets.split("\n"):
        if target.byte_length() != 0:
            var fields = target.split(" ")
            var name = String(fields[1])
            if name.startswith("beam."):
                applied = (
                    add_elastic_beam_force_derivative(
                        model, u, Int(fields[0]), String(name[byte=5:]), force
                    )
                    or applied
                )
                continue
            applied = (
                add_elastic_brick_force_derivative(
                    model,
                    state,
                    u,
                    Int(fields[0]),
                    String(fields[1]),
                    force,
                )
                or applied
            )
    if not applied:
        return force^
    var K = assemble_global_stiffness_typed(model.assembly, state, u)
    if model.has_transformation_mpc:
        K = _collapse_matrix_by_mpc(
            K, model.mpc_row_offsets, model.mpc_dof_pool, model.mpc_coeff_pool
        )
        force = _collapse_vector_by_mpc(
            force, model.mpc_row_offsets, model.mpc_dof_pool, model.mpc_coeff_pool
        )
    var count = len(model.free)
    var reduced: List[List[Float64]] = []
    var rhs = List[Float64](length=count, fill=0.0)
    for i in range(count):
        var row = model.free[i]
        rhs[i] = force[row]
        reduced.append(List[Float64](length=count, fill=0.0))
        for j in range(count):
            reduced[i][j] = K[row][model.free[j]]
    var result = gaussian_elimination(reduced, rhs)
    var derivative = List[Float64](length=model.total_dofs, fill=0.0)
    for i in range(count):
        derivative[model.free[i]] = result[i]
    if model.has_transformation_mpc:
        _enforce_mpc_values(
            derivative,
            model.constrained,
            model.mpc_slave_dof,
            model.mpc_row_offsets,
            model.mpc_dof_pool,
            model.mpc_coeff_pool,
        )
    return derivative^
