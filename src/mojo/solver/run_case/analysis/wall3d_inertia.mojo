"""Element inertia corrections for residuals that differ from getMass()."""

from solver.assembly.frame_mass import FrameMass

from elements.sfi_mvlem_3d import sfi_mvlem_3d_inertia_correction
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


def add_component_inertia_correction(
    mut mats: TransientSparseMatrices,
    elements: List[ElementInput],
    frame_masses: List[FrameMass],
    elem_dof_offsets: List[Int],
    elem_free_pool: List[Int],
):
    for i in range(len(frame_masses)):
        ref mass = frame_masses[i]
        var e = mass.element
        if not elements[e].component_stiffness:
            continue
        # ComponentElement2d's inertia force uses its lumped mass even
        # when -cMass enabled a consistent matrix for the tangent.
        if len(mats.inertia_mass_correction) == 0:
            mats.inertia_mass_correction.resize(mats.nnz(), 0.0)
            mats.support_inertia_correction.resize(len(mats.assembler.support_values), 0.0)
        var correction = List[Float64](capacity=len(mass.matrix))
        for value in mass.matrix:
            correction.append(-value)
        swap(mats.assembler.values, mats.inertia_mass_correction)
        swap(mats.assembler.support_values, mats.support_inertia_correction)
        mats.assembler.add_element_matrix_flat(
            e, elem_free_pool, elem_dof_offsets[e], 6, correction
        )
        swap(mats.assembler.values, mats.inertia_mass_correction)
        swap(mats.assembler.support_values, mats.support_inertia_correction)
