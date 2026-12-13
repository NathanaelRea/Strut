from solver.run_case.input_types import (
    CaseInput,
    ElementInput,
    NodeInput,
    RecorderInput,
    SectionInput,
)
from solver.run_case.recorder_sink import append_recorder_field as append_value
from tag_types import RecorderTypeTag
from .args import expect, require


def xml_header(metadata: String) -> String:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n <OpenSees\n  xmlns:xsi ='
        ' "http://www.w3.org/2001/XMLSchema-instance"\n  xsi:noNamespaceSchemaLocation ='
        ' "http://OpenSees.berkeley.edu/xml-schema/xmlns/OpenSees.xsd">\n'
        + metadata
        + "    <Data>\n"
    )


def _escaped_xml(value: String) -> String:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _response_type(label: String) -> String:
    return "        <ResponseType>" + _escaped_xml(label) + "</ResponseType>\n"


def node_metadata(
    node: NodeInput,
    recorder: RecorderInput,
    dofs: List[Int],
    precision: Int,
) raises -> String:
    var prefix: String
    if recorder.type_tag == RecorderTypeTag.NodeDisplacement:
        prefix = "D"
    elif recorder.type_tag == RecorderTypeTag.NodeVelocity:
        prefix = "V"
    elif recorder.type_tag == RecorderTypeTag.NodeAcceleration:
        prefix = "A"
    else:
        require(recorder.type_tag == RecorderTypeTag.NodeReaction, "XML node recorder response")
        prefix = "R"
    var text = String('    <NodeOutput nodeTag="', node.id, '"')
    var coordinates = [node.x, node.y, node.z]
    var format = "%." + String(precision) + "g"
    for i in range(3):
        text += String(" coord", i + 1, '="')
        append_value(text, coordinates[i] if i < node.coordinate_count else 0.0, format)
        text += '"'
    text += ">\n"
    for i in range(recorder.dof_count):
        text += _response_type(prefix + String(dofs[recorder.dof_offset + i]))
    return text + "    </NodeOutput>\n"


def beam_and_truss_metadata(
    element: ElementInput,
    recorder: RecorderInput,
    nodes: Dict[Int, NodeInput],
) raises -> String:
    require(
        recorder.section_count == 0 and recorder.dof_count == 0, "XML element recorder selection"
    )
    var element_class: String
    var labels: List[String] = []
    if element.type in ["truss", "corotTruss"]:
        element_class = "Truss"
        if recorder.type_tag == RecorderTypeTag.ElementForce:
            var dofs = nodes[element.node_1].ndf
            require(dofs <= 3, "XML truss global force with more than three node DOFs")
            for end in range(1, 3):
                for dof in range(1, dofs + 1):
                    labels.append(String("P", end, "_", dof))
        elif recorder.type_tag == RecorderTypeTag.ElementBasicForce:
            labels = ["N"]
        elif recorder.type_tag == RecorderTypeTag.ElementDeformation:
            labels = ["U"]
        else:
            require(False, "XML truss recorder response")
    elif element.type == "elasticBeamColumn2d":
        element_class = "ElasticBeam2d"
        if recorder.type_tag == RecorderTypeTag.ElementForce:
            labels = ["Px_1", "Py_1", "Mz_1", "Px_2", "Py_2", "Mz_2"]
        elif recorder.type_tag == RecorderTypeTag.ElementLocalForce:
            labels = ["N_1", "V_1", "M_1", "N_2", "V_2", "M_2"]
        elif recorder.type_tag == RecorderTypeTag.ElementBasicForce:
            labels = ["N", "M_1", "M_2"]
        elif recorder.type_tag == RecorderTypeTag.ElementDeformation:
            labels = ["eps", "theta1", "theta2"]
        else:
            require(False, "XML elastic beam recorder response")
    else:
        require(False, "XML recorder metadata for " + element.type)
        return ""
    var text = String(
        '    <ElementOutput eleType="',
        _escaped_xml(element_class),
        '" eleTag="',
        element.id,
        '" node1="',
        element.node_1,
        '" node2="',
        element.node_2,
        '">\n',
    )
    for label in labels:
        text += _response_type(label)
    return text + "    </ElementOutput>\n"


def shell_q4_metadata(
    input: CaseInput, element: ElementInput, recorder: RecorderInput, precision: Int
) raises -> String:
    var text = String(
        '    <ElementOutput eleType="ASDShellQ4" eleTag="',
        element.id,
        '" node1="',
        element.node_1,
        '" node2="',
        element.node_2,
        '" node3="',
        element.node_3,
        '" node4="',
        element.node_4,
        '">\n',
    )
    require(recorder.dof_count == 0, "Tcl -xml ASDShellQ4 recorder DOF selection")
    if recorder.type_tag == RecorderTypeTag.ElementForce:
        for dof in range(1, 25):
            text += _response_type("P" + String(dof))
        return text + "    </ElementOutput>\n"
    var point = recorder.integration_point
    require(
        recorder.type_tag == RecorderTypeTag.QuadStress and 0 <= point < 4,
        "Tcl -xml ASDShellQ4 recorder response",
    )
    var format = "%." + String(precision) + "g"
    var coordinate = 0.577350269189626
    text += String('        <GaussPoint number="', point + 1, '" eta="')
    append_value(text, coordinate if point in [1, 2] else -coordinate, format)
    text += '" neta="'
    append_value(text, coordinate if point >= 2 else -coordinate, format)
    text += '">\n'
    for section in input.sections:
        if section.id != element.section:
            continue
        require(
            section.type == "LayeredShellSection" and not section.thermal_shell,
            "Tcl -xml ASDShellQ4 recorder section " + section.type,
        )
        if recorder.shell_fiber == 0:
            text += String(
                '            <SectionOutput secType="LayeredShellFiberSection" secTag="',
                section.id,
                '">\n',
            )
            for label in ["Fxx", "Fyy", "Fxy", "Mxx", "Myy", "Mxy", "Vxz", "Vyz"]:
                text += "        " + _response_type(label)
            text += "            </SectionOutput>\n"
        else:
            text += _layered_shell_fiber_metadata(input, section, recorder.shell_fiber, format)
        return text + "        </GaussPoint>\n    </ElementOutput>\n"
    raise Error("unsupported Tcl -xml ASDShellQ4 recorder section")


def _layered_shell_fiber_metadata(
    input: CaseInput, section: SectionInput, fiber: Int, mut format: String
) raises -> String:
    require(1 <= fiber <= section.shell_layer_count, "Tcl -xml ASDShellQ4 recorder fiber")
    var offset = section.shell_layer_offset
    ref layer = input.shell_layers[offset + fiber - 1]
    var height = 0.0
    for j in range(section.shell_layer_count):
        height += input.shell_layers[offset + j].thickness
    require(height > 0.0, "Tcl -xml ASDShellQ4 recorder section thickness")
    var location = 0.0
    for j in range(fiber - 1):
        var thickness = input.shell_layers[offset + j].thickness
        location += thickness
        location += thickness
    location += layer.thickness
    var z = 0.5 * height * (location * (1.0 / height) - 1.0)
    var weight = 0.5 * height * (2.0 * layer.thickness / height)
    var text = String('            <FiberOutput number="', fiber, '" zLoc="')
    append_value(text, z, format)
    text += '" thickness="'
    append_value(text, weight, format)
    text += '">\n'
    text += String(
        '                <NdMaterialOutput matType="ElasticIsotropicMaterial" matTag="',
        layer.material,
        '">\n',
    )
    # NDMaterial::setResponse uses its generic labels for a PlateFiber vector.
    for _ in range(5):
        text += "            " + _response_type("UnknownStress")
    return text + "                </NdMaterialOutput>\n            </FiberOutput>\n"
