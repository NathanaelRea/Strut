from elements.beam_integration import beam_integration_is_supported, beam_integration_xi_weight
from sections.fiber3d import collect_nd_fiber_geometry
from .commands.class_types import uniaxial_class_name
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
    elif element.type == "forceBeamColumn3d":
        element_class = "ForceBeamColumn3d"
        if recorder.type_tag == RecorderTypeTag.ElementForce:
            for end in range(1, 3):
                for component in ["Px", "Py", "Pz", "Mx", "My", "Mz"]:
                    labels.append(String(component, "_", end))
        elif (
            recorder.local_element_response == "beamLocal basicForce"
            or recorder.type_tag == RecorderTypeTag.ElementBasicForce
        ):
            labels = ["N", "Mz_1", "Mz_2", "My_1", "My_2", "T"]
        elif (
            recorder.type_tag == RecorderTypeTag.ElementLocalForce
            and recorder.local_element_response in ["", "loadedLocalForce"]
        ):
            for end in range(1, 3):
                for component in ["N", "Vy", "Vz", "T", "My", "Mz"]:
                    labels.append(String(component, "_", end))
        elif recorder.type_tag == RecorderTypeTag.ElementDeformation:
            labels = ["eps", "thetaZ_1", "thetaZ_2", "thetaY_1", "thetaY_2", "thetaX"]
        else:
            require(False, "XML ForceBeamColumn3d recorder response")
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
    var text = _element_header(element, element_class)
    for label in labels:
        text += _response_type(label)
    return text + "    </ElementOutput>\n"


def _element_header(element: ElementInput, element_class: String) -> String:
    return String(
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


def spatial_section_metadata(
    input: CaseInput, element: ElementInput, recorder: RecorderInput, precision: Int
) raises -> String:
    require(
        recorder.section_count == 1
        and recorder.dof_count == 0
        and beam_integration_is_supported(element.integration, element.num_int_pts),
        "XML ForceBeamColumn3d section selection",
    )
    var point = input.recorder_sections_pool[recorder.section_offset]
    require(1 <= point <= element.num_int_pts, "XML ForceBeamColumn3d integration point")
    var xi = beam_integration_xi_weight(element.integration, element.num_int_pts, point - 1)[0]
    var format = "%." + String(precision) + "g"
    var text = _element_header(element, "ForceBeamColumn3d")
    text += String('        <GaussPointOutput number="', point, '" eta="')
    append_value(text, 2.0 * xi - 1.0, format)
    text += '">\n'
    for section in input.sections:
        if section.id != element.section:
            continue
        require(
            section.type == "FiberSection3d"
            and not section.nd_fiber
            and section.mixed_point_count == 0,
            "XML spatial fiber section",
        )
        if recorder.continuum_response == "section forceAndDeformation":
            text += String(
                '            <SectionOutput secType="FiberSection3d" secTag="', section.id, '">\n'
            )
            for label in ["eps", "kappaZ", "kappaY", "theta", "P", "Mz", "My", "T"]:
                text += "        " + _response_type(label)
            text += "            </SectionOutput>\n"
        else:
            var words = recorder.continuum_response.split(" ")
            require(
                len(words) == 3 and words[0] == "index" and words[2] == "stressStrain",
                "XML spatial fiber response",
            )
            var index = Int(words[1])
            var tag_count = 0
            for material in input.materials:
                tag_count = max(tag_count, material.id + 1)
            require(
                section.fiber_patch_offset + section.fiber_patch_count <= len(input.fiber_patches)
                and section.fiber_layer_offset + section.fiber_layer_count
                <= len(input.fiber_layers)
                and section.fiber_offset + section.fiber_count <= len(input.fibers)
                and section.fiber_patch_count + section.fiber_layer_count + section.fiber_count > 0,
                "XML spatial fiber geometry",
            )
            var geometry = collect_nd_fiber_geometry(
                section, input.fiber_patches, input.fiber_layers, input.fibers, tag_count
            )
            require(0 <= index < len(geometry[0]), "XML spatial fiber index")
            ref cell = geometry[0][index]
            text += '            <FiberOutput yLoc="'
            append_value(text, cell.y, format)
            text += '" zLoc="'
            append_value(text, cell.z, format)
            text += '" area="'
            append_value(text, cell.area, format)
            text += '">\n'
            var kind = String()
            for material in input.materials:
                if material.id == cell.def_index:
                    kind = uniaxial_class_name(material.type)
                    break
            require(kind != "", "XML spatial fiber material")
            text += String(
                '                <UniaxialMaterialOutput matType="',
                _escaped_xml(kind),
                '" matTag="',
                cell.def_index,
                '">\n',
            )
            for label in ["sig11", "eps11"]:
                text += "            " + _response_type(label)
            text += "                </UniaxialMaterialOutput>\n            </FiberOutput>\n"
        return text + "        </GaussPointOutput>\n    </ElementOutput>\n"
    raise Error("unknown XML spatial fiber section")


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
