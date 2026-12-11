from std.math import sqrt
from materials.uniaxial.core import UniMaterialDef
from solver.assembly.context import AssemblyModel, AssemblyState
from tag_types import UniMaterialTypeTag
from .input_types import ElementParameterUpdate


def truss_material_parameter(definition: UniMaterialDef, name: String) -> Optional[Float64]:
    if definition.mat_type == UniMaterialTypeTag.Elastic:
        if name in ["E", "Epos"]:
            return definition.p0
        if name == "Eneg":
            return definition.p2
        if name == "eta":
            return definition.p1
    elif definition.mat_type == UniMaterialTypeTag.Steel01:
        if name == "E":
            return definition.p1
        if name in ["sigmaY", "fy", "Fy"]:
            return definition.p0
        if name == "b":
            return definition.p2
    elif definition.mat_type == UniMaterialTypeTag.Hardening:
        if name == "E":
            return definition.p0
        if name in ["sigmaY", "fy", "Fy"]:
            return definition.p1
        if name in ["Hiso", "H_iso"]:
            return definition.p2
        if name in ["Hkin", "H_kin"]:
            return definition.p3
    return None


def update_truss_material(mut definition: UniMaterialDef, name: String, value: Float64) -> Bool:
    if definition.mat_type == UniMaterialTypeTag.Elastic:
        if name == "E":
            definition.p0 = value
            definition.p2 = value
        elif name == "Epos":
            definition.p0 = value
        elif name == "Eneg":
            definition.p2 = value
        elif name == "eta":
            definition.p1 = value
        else:
            return False
        definition.p3 = 1.0 if definition.p0 != definition.p2 else 0.0
        return True
    if definition.mat_type == UniMaterialTypeTag.Steel01:
        if name == "E":
            definition.p1 = value
        elif name in ["sigmaY", "fy", "Fy"]:
            definition.p0 = value
        elif name == "b":
            definition.p2 = value
        else:
            return False
        # Updated Steel01 uses the committed stress and strain as its elastic predictor.
        definition.p11 = 1.0
        return True
    if definition.mat_type == UniMaterialTypeTag.Hardening:
        if name == "E":
            definition.p0 = value
        elif name in ["sigmaY", "fy", "Fy"]:
            definition.p1 = value
        elif name in ["Hiso", "H_iso"]:
            definition.p2 = value
        elif name in ["Hkin", "H_kin"]:
            definition.p3 = value
        else:
            return False
        return True
    return False


def apply_truss_material_update(
    mut model: AssemblyModel,
    mut domain: AssemblyState,
    mut private_definitions: Dict[Int, Int],
    update: ElementParameterUpdate,
    u: List[Float64],
    velocity: List[Float64],
):
    if update.element < 0 or update.element >= len(model.elem_id_to_index):
        return
    var e = model.elem_id_to_index[update.element]
    if e < 0:
        return
    ref element = model.typed_elements[e]
    var state_index = model.elem_uniaxial_state_ids[model.elem_uniaxial_offsets[e]]
    var old_definition = model.uniaxial_defs[model.uniaxial_state_defs[state_index]]
    var definition = old_definition
    if not update_truss_material(definition, update.parameter, update.value):
        return
    if state_index not in private_definitions:
        private_definitions[state_index] = len(model.uniaxial_defs)
        model.uniaxial_defs.append(definition)
    else:
        model.uniaxial_defs[private_definitions.get(state_index, -1)] = definition
    model.uniaxial_state_defs[state_index] = private_definitions.get(state_index, -1)

    ref state = domain.uniaxial_states[state_index]
    if definition.mat_type == UniMaterialTypeTag.Elastic:
        var old_tangent = old_definition.p2 if state.eps_t < 0.0 else old_definition.p0
        var old_committed = old_definition.p2 if state.eps_c < 0.0 else old_definition.p0
        var tangent = definition.p2 if state.eps_t < 0.0 else definition.p0
        var committed = definition.p2 if state.eps_c < 0.0 else definition.p0
        var rate = 0.0
        if definition.p1 != old_definition.p1 and len(velocity):
            var a = element.node_index_1
            var b = element.node_index_2
            ref first = model.typed_nodes[a]
            ref last = model.typed_nodes[b]
            var delta = (
                SIMD[DType.float64, 4](
                    last.x - first.x,
                    last.y - first.y,
                    last.z - first.z,
                    0.0,
                )
                + element.truss_reference_shift
            )
            var length = sqrt((delta * delta).reduce_add())
            if element.type == "corotTruss":
                for j in range(model.ndm):
                    delta[j] += (
                        u[b * model.ndf + j]
                        - u[a * model.ndf + j]
                        - element.truss_initial_displacement[j]
                    )
                length *= sqrt((delta * delta).reduce_add())
            else:
                length *= length
            if length != 0.0:
                for j in range(model.ndm):
                    rate += (
                        delta[j]
                        * (velocity[b * model.ndf + j] - velocity[a * model.ndf + j])
                        / length
                    )
        var damping_change = (definition.p1 - old_definition.p1) * rate
        state.sig_t += (tangent - old_tangent) * state.eps_t + damping_change
        state.sig_c += (committed - old_committed) * state.eps_c + damping_change
        state.tangent_t = tangent
        state.tangent_c = committed
        state.damping_tangent = definition.p1
    elif definition.mat_type == UniMaterialTypeTag.Steel01:
        # Steel01::updateParameter assigns Ttangent and leaves the stresses alone.
        state.tangent_t = definition.p1
