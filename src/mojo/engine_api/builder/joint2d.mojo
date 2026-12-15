from engine_api.case_builder import CaseBuilder, require_builder
from engine_api.builder.elements import append_element, set_element_nodes
from elements.joint2d_damage import Joint2DDamageDef
from solver.run_case.input_types import ElementInput


def define_joint_damage(mut s: CaseBuilder, tag: Int, var definition: Joint2DDamageDef):
    s.elements_state.joint_damage_models[tag] = definition^


def add_joint2d(
    mut s: CaseBuilder,
    tag: Int,
    nodes: List[Int],
    center: Int,
    var materials: List[Int],
    mode: Int,
    damage: List[Int],
) raises:
    require_builder(s.dimension == 2 and s.dofs == 3 and center not in s.nodes)
    require_builder(not has_joint_center(s, center) and mode in [0, 1, 2])
    require_builder(len(nodes) == 4 and len(materials) == 5 and len(damage) in [0, 1, 5])
    var element = ElementInput()
    element.id = tag
    element.type = "Joint2D"
    set_element_nodes(s, element, nodes)
    element.joint_center = center
    element.joint_large_displacement = mode
    for i in range(4):
        if materials[i] == 0:
            materials[i] = -1
    for i in range(len(damage)):
        var damage_tag = damage[i]
        require_builder(damage_tag == 0 or damage_tag in s.elements_state.joint_damage_models)
        # The short OpenSees form resolves the tag but drops the damage model.
        if len(damage) == 5:
            if damage_tag and materials[i] != -1:
                element.joint_damage.append(s.elements_state.joint_damage_models[damage_tag].copy())
            else:
                element.joint_damage.append(None)
    element.joint_materials = materials^
    append_element(s, element^)


def has_joint_center(s: CaseBuilder, tag: Int) -> Bool:
    if tag not in s.elements_state.joint_center_tags:
        return False
    for element in s.input.elements:
        if element.type == "Joint2D" and element.joint_center == tag:
            return True
    return False


def fix_joint_center(mut s: CaseBuilder, tag: Int, flags: List[Int]) raises -> Bool:
    if tag not in s.elements_state.joint_center_tags:
        return False
    for i in range(len(s.input.elements)):
        ref element = s.input.elements[i]
        if element.type in ["Joint2D", "Joint3D"] and element.joint_center == tag:
            var count = 4 if element.type == "Joint2D" else 9
            require_builder(len(flags) == count)
            var fixities = 0
            for dof in range(count):
                require_builder(flags[dof] in [0, 1])
                fixities |= flags[dof] << dof
            element.joint_center_fix |= fixities
            return True
    return False
