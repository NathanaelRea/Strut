from materials.uniaxial.core import UniMaterialDef, UniMaterialState, uni_mat_initial_tangent
from materials.uniaxial.parallel import make_parallel_def
from tag_types import UniMaterialTypeTag


def tpb1d_material(v: List[Float64]) -> UniMaterialDef:
    """Parallel sliding and gap springs used by OpenSees TPB1D."""
    var mu1 = v[0]
    var mu2 = v[1]
    var mu3 = v[2]
    var l1 = v[3] - v[6]
    var l2 = v[4] - v[7]
    var l3 = v[5] - v[8]
    var limit2 = l2 / v[4] * (v[10] - v[13]) / 2
    var limit3 = l3 / v[5] * (v[11] - v[14]) / 2
    var weight = v[15]

    var k11 = weight * mu1
    var k52 = 1.0 / (2 * l1)
    var k42 = 1.0 / (l1 + l3) - k52
    var k32 = 1.0 / (l2 + l3) - 1.0 / (l1 + l3)
    var k22 = 1.0 / (l1 + l2) - 1.0 / (l2 + l3)
    var k12 = 1.0 / (2 * l1) - 1.0 / (l1 + l2)

    var yield1 = mu1 / k11
    var yield2 = 2 * l1 * (mu2 - mu1)
    var yield3 = l1 * (mu2 + mu3 - 2 * mu1) + l2 * (mu3 - mu2)
    var yield4 = yield3 + (limit2 / l2 + mu2 - mu3) * (l2 + l3)
    var yield5 = yield4 + (limit3 / l3 - limit2 / l2 + mu3 - mu2) * (l1 + l3)

    var springs = List[UniMaterialDef]()
    var pp = UniMaterialTypeTag.ElasticPP
    springs.append(UniMaterialDef(pp, k11 - k52, yield1, -yield1, 0.0))
    springs.append(UniMaterialDef(pp, weight * k12, yield2, -yield2, 0.0))
    springs.append(UniMaterialDef(pp, weight * k22, yield3, -yield3, 0.0))
    var elastic = [weight * k32, weight * k42]
    var gaps = [yield4, yield5]
    for i in range(2):
        springs.append(UniMaterialDef(UniMaterialTypeTag.Elastic, elastic[i], 0.0, 0.0, 0.0))
        # EPPGapMaterial replaces a zero modulus with a nominal yield stiffness.
        var modulus = -elastic[i] if elastic[i] != 0.0 else abs(50 * weight) / 0.002
        for sign in [1.0, -1.0]:
            springs.append(
                UniMaterialDef(
                    UniMaterialTypeTag.ElasticPPGap,
                    modulus,
                    sign * 50 * weight,
                    sign * gaps[i],
                    0.0,
                )
            )
    springs.append(UniMaterialDef(pp, weight * k52, 1000 * yield5, -1000 * yield5, 0.0))
    return make_parallel_def(springs, List[Float64](length=10, fill=1.0))


def tpb1d_response(
    name: String, component: Int, definition: UniMaterialDef, state: UniMaterialState
) -> List[Float64]:
    ref springs = state.components.value()
    if name == "stresses" and component == 0:
        var stresses = List[Float64]()
        for spring in springs:
            stresses.append(spring.sig_t)
        return stresses^
    if component < 0 or component > len(springs):
        return []
    var stress = state.sig_t
    var strain = state.eps_t
    var tangent = state.tangent_t
    var initial = definition.p0
    if component > 0:
        ref spring = springs[component - 1]
        stress = spring.sig_t
        strain = spring.eps_t
        tangent = spring.tangent_t
        initial = uni_mat_initial_tangent(definition.components.value()[][component - 1].definition)
    if name == "stress":
        return [stress]
    if name == "strain":
        return [strain]
    if name == "tangent":
        return [tangent]
    if name == "plasticStrain":
        return [strain - stress / initial]
    if name in ["stressStrain", "stressANDstrain", "stressAndStrain"]:
        return [stress, strain]
    if name in ["stressStrainTangent", "stressANDstrainANDtangent"]:
        return [stress, strain, tangent]
    return []
