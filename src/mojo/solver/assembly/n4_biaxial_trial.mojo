from elements.corot_truss import TrussVector
from elements.n4_biaxial_truss import N4Displacements
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_set_trial_strain_rate,
)
from materials.uniaxial.ops import uniaxial_set_trial_strain_with_transverse
from solver.assembly.stiffness_internal_shared import _elem_dof
from solver.run_case.input_types import ElementInput
from tag_types import UniMaterialTypeTag


def _n4_displacements(elem: ElementInput, dimension: Int, values: List[Float64]) -> N4Displacements:
    var disp = N4Displacements(fill=TrussVector(0.0))
    if len(values) > 0:
        var ndf = elem.dof_count // 4
        for i in range(4):
            for j in range(dimension):
                disp[i][j] = values[_elem_dof(elem, ndf * i + j)]
    return disp^


def n4_biaxial_response(
    elem: ElementInput,
    displacements: List[Float64],
    velocity: List[Float64],
    dt: Float64,
    materials: List[UniMaterialDef],
    definitions: List[Int],
    mut states: List[UniMaterialState],
    state_ids: List[Int],
    offset: Int,
    form_tangent: Bool,
    initial_tangent: Bool = False,
    update_materials: Bool = True,
) -> Tuple[List[Float64], List[Float64]]:
    ref geometry = elem.n4_biaxial[0]
    var ndf = elem.dof_count // 4
    var disp = _n4_displacements(elem, geometry.dimension, displacements)
    var vel = _n4_displacements(elem, geometry.dimension, velocity)
    var transverse = geometry.transverse(disp)
    var force = List[Float64](length=elem.dof_count, fill=0.0)
    var tangent = List[Float64]()
    if form_tangent:
        tangent.resize(elem.dof_count * elem.dof_count, 0.0)
    for diagonal in range(2):
        var state_id = state_ids[offset + diagonal]
        ref material = materials[definitions[state_id]]
        ref state = states[state_id]
        if update_materials or material.mat_type == UniMaterialTypeTag.Elastic:
            var strain = geometry.axial(diagonal, disp)
            var rate = geometry.axial(diagonal, vel)
            if material.mat_type == UniMaterialTypeTag.ConcretewBeta:
                uniaxial_set_trial_strain_with_transverse(
                    material,
                    state,
                    strain,
                    transverse[0] if diagonal == 0 else transverse[1],
                    rate,
                    dt,
                )
            else:
                uniaxial_set_trial_strain_rate(material, state, strain, rate, dt)
        var axis = geometry.axis(diagonal)
        var axial_force = elem.area * state.sig_t
        for d in range(geometry.dimension):
            force[2 * diagonal * ndf + d] = -axis[d] * axial_force
            force[(2 * diagonal + 1) * ndf + d] = axis[d] * axial_force
        if form_tangent:
            var modulus = uni_mat_initial_tangent(material) if initial_tangent else state.tangent_t
            geometry.add_block(ndf, diagonal, axis, modulus * elem.area / geometry.length, tangent)
    return (force^, tangent^)
