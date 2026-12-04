from std.math import acos, cos, sin, sqrt
from elements.corot_truss import TrussVector
from materials import UniMaterialDef, UniMaterialState, uniaxial_set_trial_strain_rate
from materials.uniaxial.ops import uniaxial_set_trial_strain_with_transverse
from solver.run_case.input_types import ElementInput, NodeInput
from tag_types import UniMaterialTypeTag


def set_truss2_trial(
    elem: ElementInput,
    nodes: List[NodeInput],
    ndm: Int,
    ndf: Int,
    u: List[Float64],
    material: UniMaterialDef,
    mut state: UniMaterialState,
    axial_strain: Float64,
    rate: Float64 = 0.0,
    dt: Float64 = 0.0,
):
    if material.mat_type != UniMaterialTypeTag.ConcretewBeta:
        uniaxial_set_trial_strain_rate(material, state, axial_strain, rate, dt)
        return
    var (first, second) = elem.truss_aux.value()
    ref a = nodes[first]
    ref b = nodes[second]
    ref i = nodes[elem.node_index_1]
    ref j = nodes[elem.node_index_2]
    var axial = TrussVector(j.x - i.x, j.y - i.y, j.z - i.z, 0.0)
    var reference = TrussVector(b.x - a.x, b.y - a.y, b.z - a.z, 0.0)
    var length = 0.0
    var axial_length = 0.0
    var projection = 0.0
    for d in range(ndm):
        axial_length += axial[d] * axial[d]
        length += reference[d] * reference[d]
        projection += axial[d] * reference[d]
    length = sqrt(length)
    var theta = acos(min(1.0, max(-1.0, projection / (length * sqrt(axial_length)))))
    if theta == 0.0:
        uniaxial_set_trial_strain_rate(material, state, axial_strain, rate, dt)
        return
    var auxiliary_strain = 0.0
    if elem.type == "corotTruss":
        var current_squared = 0.0
        for d in range(ndm):
            var current = reference[d] + u[second * ndf + d] - u[first * ndf + d]
            current_squared += current * current
        auxiliary_strain = (sqrt(current_squared) - length) / length
    else:
        for d in range(ndm):
            auxiliary_strain += reference[d] * (u[second * ndf + d] - u[first * ndf + d])
        auxiliary_strain /= length * length
    var transverse = (auxiliary_strain - axial_strain * abs(cos(theta))) / abs(sin(theta))
    uniaxial_set_trial_strain_with_transverse(material, state, axial_strain, transverse, rate, dt)
