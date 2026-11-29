"""Rayleigh damping tangent selection for three-dimensional MVLEM walls."""

from std.collections import List
from elements.mvlem_3d import mvlem_3d_response
from elements.sfi_mvlem_3d import sfi_mvlem_3d_response
from materials import UniMaterialDef, UniMaterialState
from solver.assembly.shell_cache import ShellAssemblyCache
from solver.assembly.stiffness_internal_shared import _elem_dof_map, _gather_element_u
from solver.run_case.analysis.transient_sparse import TransientSparseMatrices
from solver.run_case.input_types import ElementInput
from tag_types import ElementTypeTag


def _wall3d_tangent(
    elem: ElementInput,
    u: List[Float64],
    offset: Int,
    state_ids: List[Int],
    state_defs: List[Int],
    definitions: List[UniMaterialDef],
    mut states: List[UniMaterialState],
    initial: Bool,
) -> List[Float64]:
    if elem.type_tag == ElementTypeTag.SFIMVLEM3D:
        var response = sfi_mvlem_3d_response(
            elem.wall3d[0],
            elem.wall,
            u,
            offset,
            state_ids,
            states,
            initial,
            True,
            False,
            update_materials=False,
        )
        return response.tangent.copy()
    var response = mvlem_3d_response(
        elem.wall3d[0],
        elem.wall,
        u,
        offset,
        state_ids,
        state_defs,
        definitions,
        states,
        initial,
        True,
        False,
        update_materials=False,
    )
    var tangent = List[Float64](capacity=len(response.tangent))
    for value in response.tangent:
        tangent.append(value)
    return tangent^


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
        if e in cache.wall_committed_tangents or (
            elem.type_tag != ElementTypeTag.MVLEM3D and elem.type_tag != ElementTypeTag.SFIMVLEM3D
        ):
            continue
        cache.wall_committed_tangents[e] = _wall3d_tangent(
            elem,
            _gather_element_u(_elem_dof_map(elem), u),
            offsets[e],
            state_ids,
            state_defs,
            definitions,
            states,
            False,
        )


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
        var current = _wall3d_tangent(
            elem, wall_u, offsets[e], state_ids, state_defs, definitions, states, False
        )
        var replacement: List[Float64]
        if initial:
            replacement = _wall3d_tangent(
                elem, wall_u, offsets[e], state_ids, state_defs, definitions, states, True
            )
        else:
            replacement = wall_cache.wall_committed_tangents[e].copy()
        for j in range(len(replacement)):
            replacement[j] -= current[j]
        mats.assembler.add_element_matrix_flat(
            e, elem_free_pool, elem_dof_offsets[e], elem.dof_count, replacement
        )
    if initial:
        swap(mats.assembler.values, mats.k_init)
        swap(mats.assembler.support_values, mats.support_k_init)
    else:
        swap(mats.assembler.values, mats.k_comm)
        swap(mats.assembler.support_values, mats.support_k_comm)
