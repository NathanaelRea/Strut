"""Residual-only mass correction for the SFI_MVLEM_3D inertia path."""

from elements.sfi_mvlem_3d import (
    sfi_mvlem_3d_inertia_correction,
    sfi_mvlem_3d_recorded_force,
    sfi_mvlem_3d_response,
)
from elements.mvlem_3d import WALL3D_DOFS
from materials import UniMaterialState
from solver.assembly.shell_cache import ShellAssemblyCache
from solver.assembly.stiffness_internal_shared import _elem_dof_map, _gather_element_u
from solver.run_case.analysis.transient_sparse import TransientSparseMatrices
from solver.run_case.input_types import ElementInput
from tag_types import ElementTypeTag


def add_sfi_wall_inertia_correction(
    mut mats: TransientSparseMatrices,
    elements: List[ElementInput],
    link_indices: List[Int],
    elem_dof_offsets: List[Int],
    elem_free_pool: List[Int],
):
    for e in link_indices:
        ref elem = elements[e]
        if elem.type_tag != ElementTypeTag.SFIMVLEM3D or elem.wall3d[0].node_mass == 0.0:
            continue

        if len(mats.inertia_mass_correction) == 0:
            mats.inertia_mass_correction.resize(mats.nnz(), 0.0)
            mats.support_inertia_correction.resize(len(mats.assembler.support_values), 0.0)
        var correction = sfi_mvlem_3d_inertia_correction(elem.wall3d[0], elem.dof_count)
        swap(mats.assembler.values, mats.inertia_mass_correction)
        swap(mats.assembler.support_values, mats.support_inertia_correction)
        mats.assembler.add_element_matrix_flat(
            e, elem_free_pool, elem_dof_offsets[e], elem.dof_count, correction
        )
        swap(mats.assembler.values, mats.inertia_mass_correction)
        swap(mats.assembler.support_values, mats.support_inertia_correction)


def sfi_wall_record_transient_force(
    e: Int,
    elem: ElementInput,
    displacement: List[Float64],
    velocity: List[Float64],
    acceleration: List[Float64],
    offset: Int,
    state_ids: List[Int],
    mut states: List[UniMaterialState],
    mats: TransientSparseMatrices,
    cache: ShellAssemblyCache,
) raises -> List[Float64]:
    """Read the forces from the last inertia-inclusive equilibrium evaluation."""
    var dofs = _elem_dof_map(elem)
    var u = _gather_element_u(dofs, displacement)
    var v = _gather_element_u(dofs, velocity)
    var a = _gather_element_u(dofs, acceleration)
    ref geometry = elem.wall3d[0]
    var force = sfi_mvlem_3d_recorded_force(
        geometry,
        elem.wall,
        u,
        offset,
        state_ids,
        states,
    )
    var count = elem.dof_count
    if geometry.density != 0.0:
        var metric = geometry.mass_metric()
        var correction = sfi_mvlem_3d_inertia_correction(geometry, count)
        for i in range(len(force)):
            force[i] *= 2.0
            for j in range(WALL3D_DOFS):
                force[i] += correction[i * count + j] * a[j]
        for n in range(4):
            for i in range(3):
                for j in range(3):
                    force[6 * n + i] += (
                        geometry.node_mass
                        * metric[3 * i + j]
                        * (a[6 * n + j] + mats.alpha_m * v[6 * n + j])
                    )
    for term in range(3):
        var coefficient = mats.beta_k if term == 0 else mats.beta_k_init
        if term == 2:
            coefficient = mats.beta_k_comm
        if coefficient == 0.0:
            continue
        var tangent: List[Float64]
        if term == 2:
            tangent = cache.wall_committed_tangents[e].copy()
        else:
            var response = sfi_mvlem_3d_response(
                geometry,
                elem.wall,
                u,
                offset,
                state_ids,
                states,
                term == 1,
                True,
                False,
                update_materials=False,
                converged_tangent=True,
            )
            tangent = response.tangent.copy()
        for i in range(len(force)):
            for j in range(count):
                force[i] += coefficient * tangent[i * count + j] * v[j]
    return force^
