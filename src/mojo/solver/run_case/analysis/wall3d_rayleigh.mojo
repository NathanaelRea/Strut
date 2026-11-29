"""Rayleigh damping tangent selection for three-dimensional MVLEM walls."""

from std.collections import Array, List
from elements.mvlem_3d import WALL3D_DOFS, mvlem_3d_response
from materials import UniMaterialDef, UniMaterialState
from solver.assembly.shell_cache import ShellAssemblyCache
from solver.assembly.stiffness_internal_shared import _elem_dof_map, _gather_element_u
from solver.run_case.analysis.transient_sparse import TransientSparseMatrices
from solver.run_case.input_types import ElementInput
from tag_types import ElementTypeTag


def capture_wall3d_committed_rayleigh(
    mut cache: ShellAssemblyCache,
    enabled: Bool,
    elements: List[ElementInput],
    link_indices: List[Int],
    u: List[Float64],
    definitions: List[UniMaterialDef],
    state_defs: List[Int],
    mut states: List[UniMaterialState],
    offsets: List[Int],
    state_ids: List[Int],
):
    if not enabled:
        cache.wall_committed_tangents = {}
        return
    for e in link_indices:
        ref elem = elements[e]
        if elem.type_tag != ElementTypeTag.MVLEM3D or e in cache.wall_committed_tangents:
            continue
        var response = mvlem_3d_response(
            elem.wall3d[0],
            elem.wall,
            _gather_element_u(_elem_dof_map(elem), u),
            offsets[e],
            state_ids,
            state_defs,
            definitions,
            states,
            False,
            True,
            False,
            update_materials=False,
        )
        cache.wall_committed_tangents[e] = response.tangent.copy()


def replace_wall3d_rayleigh(
    mut mats: TransientSparseMatrices,
    elements: List[ElementInput],
    wall_indices: List[Int],
    elem_dof_offsets: List[Int],
    elem_free_pool: List[Int],
    u: List[Float64],
    definitions: List[UniMaterialDef],
    state_defs: List[Int],
    mut states: List[UniMaterialState],
    offsets: List[Int],
    state_ids: List[Int],
    wall_cache: ShellAssemblyCache,
    initial: Bool,
) raises:
    if len(wall_indices) == 0:
        return
    if initial:
        swap(mats.assembler.values, mats.k_init)
        swap(mats.assembler.support_values, mats.support_k_init)
    else:
        swap(mats.assembler.values, mats.k_comm)
        swap(mats.assembler.support_values, mats.support_k_comm)
    for e in wall_indices:
        ref elem = elements[e]
        var wall_u = _gather_element_u(_elem_dof_map(elem), u)
        var current = mvlem_3d_response(
            elem.wall3d[0],
            elem.wall,
            wall_u,
            offsets[e],
            state_ids,
            state_defs,
            definitions,
            states,
            False,
            True,
            False,
            update_materials=False,
        )
        var replacement: Array[Float64, WALL3D_DOFS * WALL3D_DOFS]
        if initial:
            var response = mvlem_3d_response(
                elem.wall3d[0],
                elem.wall,
                wall_u,
                offsets[e],
                state_ids,
                state_defs,
                definitions,
                states,
                True,
                True,
                False,
                update_materials=False,
            )
            replacement = response.tangent.copy()
        else:
            replacement = wall_cache.wall_committed_tangents[e].copy()
        for j in range(len(replacement)):
            replacement[j] -= current.tangent[j]
        mats.assembler.add_element_matrix_borrowed(
            e,
            elem_free_pool,
            elem_dof_offsets[e],
            WALL3D_DOFS,
            Pointer(to=replacement[0]),
            len(replacement),
        )
    if initial:
        swap(mats.assembler.values, mats.k_init)
        swap(mats.assembler.support_values, mats.support_k_init)
    else:
        swap(mats.assembler.values, mats.k_comm)
        swap(mats.assembler.support_values, mats.support_k_comm)
