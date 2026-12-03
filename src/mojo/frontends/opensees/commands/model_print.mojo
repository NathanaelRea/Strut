from std.ffi import external_call
from engine_api.case_builder import CaseBuilder
from solver.run_case.session import SessionQuery
from frontends.opensees.args import CommandArgs, expect
from frontends.opensees.commands.domain_queries import element_nodes
from frontends.opensees.commands.element_classes import element_class_catalog, element_class_key
from frontends.opensees.session import OpenSeesSession
from tag_types import TimeSeriesTypeTag
from solver.run_case.input_types import ElementInput, SectionInput


struct ModelMetadata(Movable):
    var fields: Dict[String, String]
    var types: Dict[String, List[String]]
    var units: Dict[String, String]

    def __init__(out self):
        self.fields = {}
        self.types = {}
        self.units = {}

    def update[A: CommandArgs](mut self, args: A) raises:
        expect(args.count() > 1, "metaData requires arguments")
        var scalar_flags: List[String] = ["title", "contact", "description"]
        var names = [
            "title",
            "contact",
            "description",
            "modelType",
            "analysisType",
            "loadingType",
            "elementType",
            "materialType",
        ]
        var i = 1
        while i < args.count():
            var flag = args.word(i)
            var accepted = False
            for name in names:
                var capitalized = String(name[byte=:1]).upper() + String(name[byte=1:])
                if flag not in ["-" + name, "-" + capitalized, "-" + name.upper()]:
                    continue
                accepted = True
                if i + 1 < args.count():
                    i += 1
                    var value = args.word(i)
                    if name in scalar_flags:
                        self.fields[name] = value^
                    else:
                        if name not in self.types:
                            self.types[name] = []
                        self.types[name].append(value^)
                break
            expect(accepted, "unknown metaData option " + flag)
            i += 1

    def set_units[A: CommandArgs](mut self, args: A) raises:
        self.units["temperature"] = "N/A"
        for i in range(1, args.count(), 2):
            var flag = args.word(i).lower()
            var name = String(flag[byte=1:])
            self.units["temperature" if name == "temp" else name] = args.word(i + 1)

    def json_prefix(self) raises -> String:
        var text = String(
            '{\n"StructuralAnalysisModel": {\n',
            '\t"BIM": ',
            _quoted(self.fields.get("title", "unknown")),
            ",\n",
            '\t"description": ',
            _quoted(self.fields.get("description", "")),
            ",\n",
            '\t"engineer": ',
            _quoted(self.fields.get("contact", "")),
            ",\n",
            '\t"units": {\n',
        )
        for name in ["force", "length", "time", "temperature"]:
            text += String("\t\t", _quoted(name), ": ", _quoted(self.units.get(name, "")))
            text += "\n" if name == "temperature" else ",\n"
        text += "\t},\n"
        for name in ["modelType", "analysisType", "loadingType", "elementType", "materialType"]:
            if name not in self.types:
                continue
            text += String("\t", _quoted(name + "s"), ": {\n")
            ref values = self.types[name]
            for i in range(len(values)):
                text += String('\t\t"type": ', _quoted(values[i]))
                text += ",\n" if i < len(values) - 1 else "\n"
            text += "\t},\n"
        return text^


def _quoted(value: String) -> String:
    # SimulationInformation and the model Print methods write raw strings.
    return String('"', value, '"')


def _number(value: Float64) -> String:
    var buffer = Array[UInt8, 64](fill=0)
    var length = external_call["strfromd", Int32](
        buffer.unsafe_ptr(), UInt(len(buffer)), "%.6g".as_c_string_span(), value
    )
    return String(unsafe_from_utf8=Span(unsafe_ptr=buffer.unsafe_ptr(), length=Int(length)))


def _numbers(values: List[Float64], separator: String) -> String:
    var result = String()
    for i in range(len(values)):
        if i:
            result += separator
        result += _number(values[i])
    return result^


def _integers(values: List[Int], separator: String) -> String:
    var result = String()
    for i in range(len(values)):
        if i:
            result += separator
        result += String(values[i])
    return result^


def _array(values: List[Float64]) -> String:
    return String("[", _numbers(values, ", "), "]")


def _node_coordinates(builder: CaseBuilder, tag: Int) raises -> List[Float64]:
    ref node = builder.nodes[tag]
    var values: List[Float64] = [node.x]
    if node.coordinate_count > 1:
        values.append(node.y)
    if node.coordinate_count > 2:
        values.append(node.z)
    return values^


def _node_mass(builder: CaseBuilder, tag: Int, width: Int) raises -> List[Float64]:
    var mass: List[Float64] = []
    for dof in range(1, width + 1):
        if (tag, dof) in builder.mass_indices:
            if len(mass) == 0:
                mass.resize(width, 0.0)
            mass[dof - 1] = builder.input.masses[builder.mass_indices[(tag, dof)]].value
    return mass^


def _node_json(builder: CaseBuilder, tag: Int) raises -> String:
    var width = builder.nodes[tag].ndf
    var row = String(
        '{"name": ', tag, ', "ndf": ', width, ', "crd": ', _array(_node_coordinates(builder, tag))
    )
    var mass = _node_mass(builder, tag, width)
    if len(mass):
        row += String(', "mass": ', _array(mass))
    return row + "}"


def _node_text(mut session: OpenSeesSession, tag: Int, flag: Int, tcl: Bool) raises -> String:
    var width = session.builder.nodes[tag].ndf
    var components: List[Float64] = []
    for i in range(width):
        components.append(session.node_state_component(tag, width, 0, i + 1))
    if flag == 1:
        return String(tag, "  ", _numbers(components, " "), " \n")
    if flag != 0:
        return ""
    var row = String(
        "\n Node: ",
        tag,
        "\n\tCoordinates  : ",
        _numbers(_node_coordinates(session.builder, tag), " "),
        " \n",
    )
    var has_state = (
        session.opened or tag in session.committed_node_edits or tag in session.trial_node_edits
    )
    if tcl and not has_state:
        for element in session.builder.input.elements:
            if (
                element.id not in session.builder.analysis_state.removed_elements
                and tag in element_nodes(element)
            ):
                has_state = True
                break
    if has_state:
        if tag in session.trial_node_edits:
            for i in range(width):
                components[i] = session.trial_node_edits[tag][i]
        row += String("\tDisps: ", _numbers(components, " "), " \n")
        for i in range(width):
            components[i] = session.node_state_component(tag, width, 1, i + 1)
        row += String("\tVelocities   : ", _numbers(components, " "), " \n")
    var has_load = (
        session.builder.patterns_state.last_application_time != 0.0
        or len(session.builder.patterns_state.applied_nodal_loads) > 0
    )
    if tcl and not has_load:
        for key in session.builder.patterns_state.load_queries.keys():
            if tag in session.builder.patterns_state.load_queries[key].node_tags:
                has_load = True
                break
    if has_load and (tcl or has_state):
        for i in range(width):
            components[i] = session.builder.patterns_state.applied_nodal_loads.get(
                (tag, i + 1), 0.0
            )
        row += String("\t unbalanced Load: ", _numbers(components, " "), " \n")
    if tag in session.reactions:
        row += String("\t reaction: ", _numbers(session.reactions[tag], " "), " \n")
    var mass = _node_mass(session.builder, tag, width)
    if len(mass):
        row += "\tMass : \n"
        for i in range(width):
            for j in range(width):
                row += String(_number(mass[i] if i == j else 0.0), " ")
            row += "\n"
        row += String(
            "\n\t Rayleigh Factor: alphaM: ",
            _number(session.builder.analysis_state.node_rayleigh.get(tag, 0.0)),
            "\n",
        )
        for i in range(width):
            components[i] = session.nodal_rayleigh_force(tag, width, i + 1)
        row += String("\t Rayleigh Forces: ", _numbers(components, " "), " \n")
    if session.query_numbered:
        var response = session.solver.query(SessionQuery("nodeDOFs", tag, "", False, 1))
        ref dofs = response.values
        var indices: List[Int] = []
        for i in range(len(dofs)):
            indices.append(Int(dofs[i]))
        row += String("\tID : ", _integers(indices, " "), " \n")
    return row + "\n"


def _section(builder: CaseBuilder, tag: Int) -> SectionInput:
    for section in builder.input.sections:
        if section.id == tag:
            return section
    return SectionInput()


def _float_property(name: String, value: Float64) -> String:
    return String(", ", _quoted(name), ": ", _number(value))


def _string_property(name: String, value: String) -> String:
    return String(", ", _quoted(name), ": ", _quoted(value))


def _section_properties(section: SectionInput, spatial: Bool) -> String:
    var row = _float_property("E", section.E)
    if spatial:
        row += _float_property("G", section.G)
    row += _float_property("A", section.A)
    if spatial:
        row += _float_property("Jx", section.J)
        row += _float_property("Iy", section.Iy)
    row += _float_property("Iz", section.Iz if spatial or section.Iz else section.I)
    return row^


def _section_json(builder: CaseBuilder, section: SectionInput, kind: String) -> String:
    var row = String('{"name": ', _quoted(String(section.id)), _string_property("type", kind))
    if kind in ["ElasticSection2d", "ElasticSection3d"]:
        row += _section_properties(section, kind == "ElasticSection3d")
    elif kind in ["FiberSection2d", "FiberSection3d"]:
        row += ', "fibers": ['
        for i in range(section.fiber_count):
            if i:
                row += ", "
            ref fiber = builder.input.fibers[section.fiber_offset + i]
            var coord = _array([fiber.y, fiber.z if kind == "FiberSection3d" else 0.0])
            row += String(
                '{"coord": ',
                coord,
                _float_property("area", fiber.area),
                _string_property("material", String(fiber.material)),
                "}",
            )
        row += "]"
    return row + "}"


def _element_json(builder: CaseBuilder, element: ElementInput, kind: String) raises -> String:
    var row = String(
        '{"name": ',
        element.id,
        _string_property("type", kind),
        ', "nodes": [',
        _integers(element_nodes(element), ", "),
        "]",
    )
    if kind in ["Truss", "CorotTruss"] and element.material >= 0:
        row += _float_property("A", element.area)
        row += _float_property("massperlength", element.rho)
        row += _string_property("material", String(element.material))
    elif kind in ["ElasticBeam2d", "ElasticBeam3d"]:
        row += _section_properties(_section(builder, element.section), kind == "ElasticBeam3d")
        row += _float_property("massperlength", element.rho)
        row += ', "release": 0' if kind == "ElasticBeam2d" else ', "releasez": 0, "releasey": 0'
        row += _string_property("crdTransformation", String(element.geom_transf_id))
    elif kind in ["DispBeamColumn2d", "DispBeamColumn3d", "ForceBeamColumn2d", "ForceBeamColumn3d"]:
        row += ', "sections": ['
        for i in range(element.num_int_pts):
            if i:
                row += ", "
            row += _quoted(String(element.section))
        row += String('], "integration": {"type": ', _quoted(element.integration), "}")
        row += _float_property("massperlength", element.rho)
        row += _string_property("crdTransformation", String(element.geom_transf_id))
    return row + "}"


def _element_text(
    mut session: OpenSeesSession, element: ElementInput, kind: String, flag: Int, tcl: Bool
) raises -> String:
    var truss = kind in ["Truss", "CorotTruss"] and element.material >= 0
    var axial = 0.0
    var strain = 0.0
    if truss and session.opened and flag in [0, 1]:
        var a = session.solver.element_response(element.id, "element_basic_force")
        var e = session.solver.element_response(element.id, "material_strain")
        if len(a):
            axial = a[0]
        if len(e):
            strain = e[0]
    if flag == 1 and truss:
        return String(element.id, "  ", _number(strain), "  ", _number(axial), "\n")
    if flag != 0:
        return ""
    var row = String("Element: ", element.id, " type: ", kind, " ")
    if element.node_count == 2:
        row += String(" iNode: ", element.node_1, " jNode: ", element.node_2)
    else:
        row += " nodes: " + _integers(element_nodes(element), " ")
    if truss:
        row += String(
            " Area: ",
            _number(element.area),
            " Mass/Length: ",
            _number(element.rho),
            " cMass: ",
            Int(element.use_cmass),
            " \n",
            "\t strain: ",
            _number(strain),
            " axial load: ",
            _number(axial),
        )
    if session.opened:
        var force = session.solver.element_response(element.id, "element_force")
        if len(force):
            row += String(" \n\t unbalanced load: ", _numbers(force, " "), " ")
    if truss and tcl and not session.opened:
        var width = session.builder.nodes[element.node_1].ndf
        row += " \n\t unbalanced load: "
        for _ in range(width):
            row += "-0 "
        for _ in range(session.builder.nodes[element.node_2].ndf):
            row += "0 "
    if truss:
        row += "\n \t Material: "
    return row + "\n"


def _material_properties(builder: CaseBuilder, tag: Int, kind: String, nd: Bool = False) -> String:
    for material in builder.input.materials:
        if material.id != tag or material.nd_material != nd:
            continue
        var properties = String()
        if kind == "ElasticMaterial":
            properties += _float_property("Epos", material.E)
            properties += _float_property(
                "Eneg", material.elastic_negative_modulus.or_else(material.E)
            )
            properties += _float_property("eta", material.viscous_coefficient)
        elif kind in ["Steel01", "Steel02"]:
            var steel02 = kind == "Steel02"
            properties += _float_property("E", material.E0)
            properties += _float_property("fy", material.Fy)
            properties += _float_property("b", material.b)
            if steel02:
                properties += _float_property("R0", material.R0 if material.has_r0 else 15.0)
                properties += _float_property("cR1", material.cR1 if material.has_cr1 else 0.925)
                properties += _float_property("cR2", material.cR2 if material.has_cr2 else 0.15)
            var default_hardening = 1.0 if steel02 else 55.0
            properties += _float_property("a1", material.a1)
            properties += _float_property(
                "a2", material.a2 if material.has_a2 else default_hardening
            )
            properties += _float_property("a3", material.a3)
            properties += _float_property(
                "a4", material.a4 if material.has_a4 else default_hardening
            )
            if steel02:
                properties += _float_property("sigini", material.sigInit)
        elif kind == "ElasticPPMaterial":
            ref elastic = material.direct_uniaxial_def
            properties += _float_property("E", material.E)
            properties += _float_property("epsyp", elastic.p1)
            properties += _float_property("epsyn", elastic.p2)
            properties += _float_property("eps0", elastic.p3)
        elif kind in ["Concrete01", "Concrete02"]:
            properties += _float_property("Ec", 2.0 * material.fpc / material.epsc0)
            properties += _float_property("fc", material.fpc)
            properties += _float_property("epsc", material.epsc0)
            properties += _float_property("fcu", material.fpcu)
            properties += _float_property("epscu", material.epscu)
            if kind == "Concrete02":
                properties += _float_property("ratio", material.rat)
                properties += _float_property("ft", material.ft)
                properties += _float_property("Ets", material.Ets)
        elif kind == "ElasticIsotropicMaterial":
            properties += _float_property("E", material.E)
            properties += _float_property("nu", material.nu)
            properties += _float_property("rho", material.rho)
        return properties^
    return ""


def _rows(name: String, values: List[String]) -> String:
    var text = String("\t\t", _quoted(name), ": [\n")
    for i in range(len(values)):
        text += "\t\t\t" + values[i]
        text += ",\n" if i + 1 < len(values) else "\n"
    return text + "\t\t]"


def _json_properties(session: OpenSeesSession) raises -> String:
    ref builder = session.builder
    var uniaxial_tags: List[Int] = []
    var nd_tags: List[Int] = []
    var section_tags: List[Int] = []
    for key in session.object_classes.keys():
        if key[0] == "uniaxialMaterial":
            uniaxial_tags.append(key[1])
        elif key[0] == "nDMaterial":
            nd_tags.append(key[1])
        elif key[0] == "section":
            section_tags.append(key[1])
    sort(uniaxial_tags)
    sort(nd_tags)
    sort(section_tags)
    var uniaxial: List[String] = []
    var nd: List[String] = []
    var sections: List[String] = []
    for tag in uniaxial_tags:
        var kind = session.object_classes[("uniaxialMaterial", tag)].copy()
        uniaxial.append(
            String(
                '{"name": ',
                _quoted(String(tag)),
                _string_property("type", kind),
                _material_properties(builder, tag, kind),
                "}",
            )
        )
    for tag in nd_tags:
        var kind = session.object_classes[("nDMaterial", tag)].copy()
        nd.append(
            String(
                '{"name": ',
                _quoted(String(tag)),
                _string_property("type", kind),
                _material_properties(builder, tag, kind, True),
                "}",
            )
        )
    for tag in section_tags:
        sections.append(
            _section_json(builder, _section(builder, tag), session.object_classes[("section", tag)])
        )
    var transform_tags: List[Int] = []
    for tag in builder.transforms.keys():
        transform_tags.append(tag)
    sort(transform_tags)
    var transforms: List[String] = []
    var dimensions = String(builder.dimension, "d")
    for tag in transform_tags:
        ref transform = builder.transforms[tag]
        var kind = (
            ("Corot" if transform.kind == "Corotational" else transform.kind)
            + "CrdTransf"
            + dimensions
        )
        var row = String('{"name": ', _quoted(String(tag)), _string_property("type", kind))
        if transform.orientation:
            var (x, y, z) = transform.orientation.value()
            row += String(', "vecInLocXZPlane": ', _array([x, y, z]))
        if transform.offsets[0] != 0.0 or transform.offsets[1] != 0.0:
            row += String(', "iOffset": ', _array([transform.offsets[0], transform.offsets[1]]))
        if transform.offsets[2] != 0.0 or transform.offsets[3] != 0.0:
            row += String(', "jOffset": ', _array([transform.offsets[2], transform.offsets[3]]))
        transforms.append(row + "}")
    return String(
        '\t"properties": {\n',
        _rows("uniaxialMaterials", uniaxial),
        ",\n",
        _rows("ndMaterials", nd),
        ",\n",
        _rows("sections", sections),
        ",\n",
        _rows("crdTransformations", transforms),
        "\n\t},\n",
    )


def _domain_text_head(session: OpenSeesSession, nodes: Int) -> String:
    return String(
        "Current Domain Information\n\tCurrent Time: ",
        _number(session.time),
        "\n\tCommitted Time: ",
        _number(session.time),
        "\nNODE DATA: NumNodes: ",
        nodes,
        "\n\nnumComponents: ",
        nodes,
        "\n",
    )


def _domain_text_tail(session: OpenSeesSession, tcl: Bool) raises -> String:
    ref builder = session.builder
    var sp = 0
    for tag in builder.nodes.keys():
        if tag not in builder.analysis_state.removed_nodes:
            sp += builder.nodes[tag].constraint_count
    var pressure = len(builder.elements_state.pressure_nodes)
    var mp = len(builder.input.mp_constraints)
    var eq = len(builder.input.equation_constraints)
    var patterns = len(builder.patterns_state.pattern_tags)
    var parameters = len(builder.analysis_state.parameter_values)
    var text = String(
        "\nSP_Constraints: numConstraints: ",
        sp,
        "\n\nnumComponents: ",
        sp,
        "\n",
    )
    if tcl:
        for i in range(len(builder.fixed_node_dofs)):
            var (node, dof) = builder.fixed_node_dofs[i]
            if node not in builder.analysis_state.removed_nodes:
                text += String(
                    "SP_Constraint: ",
                    i,
                    "\t Node: ",
                    node,
                    " DOF: ",
                    dof,
                    " ref value: 0 current value: 0 initial value: 0\n",
                )
    text += String(
        "\nPressure_Constraints: numConstraints: ",
        pressure,
        "\n\nnumComponents: ",
        pressure,
        "\n\nMP_Constraints: numConstraints: ",
        mp,
        "\n\nnumComponents: ",
        mp,
        "\n\nEQ_Constraints: numConstraints: ",
        eq,
        "\n\nnumComponents: ",
        mp,
        "\n\nLOAD PATTERNS: numPatterns: ",
        patterns,
        "\n\n\nnumComponents: ",
        patterns,
        "\n",
    )
    if tcl:
        var tags = builder.patterns_state.pattern_tags.copy()
        sort(tags)
        for tag in tags:
            if tag not in builder.patterns_state.load_queries:
                continue
            ref rows = builder.patterns_state.load_queries[tag]
            ref series = builder.patterns_state.series[rows.time_series].input
            text += String("Load Pattern: ", tag, "\n  Scale Factor: 1\n")
            if series.type_tag == TimeSeriesTypeTag.Linear:
                text += String("Linear Series: constant factor: ", _number(series.factor), "\n")
            elif series.type_tag == TimeSeriesTypeTag.Constant:
                text += String("Constant Series: constant factor: ", _number(series.factor), "\n")
            text += String("  Nodal Loads: \n\nnumComponents: ", len(rows.node_tags), "\n")
            var offset = 0
            for node in rows.node_tags:
                text += String("Nodal Load: ", node, " load : ")
                for i in range(builder.nodes[node].ndf):
                    text += _number(rows.node_data[offset + i]) + " "
                offset += builder.nodes[node].ndf
                text += "\n"
            text += String(
                "\n  Elemental Loads: \n\nnumComponents: ",
                len(rows.element_loads),
                "\n\n  Single Point Constraints: \n\nnumComponents: 0\n",
            )
    text += String(
        "\nPARAMETERS: numParameters: ",
        parameters,
        "\n\n\nnumComponents: ",
        parameters,
        "\n",
    )
    if tcl:
        var tags: List[Int] = []
        for tag in builder.analysis_state.parameter_values.keys():
            tags.append(tag)
        sort(tags)
        for tag in tags:
            text += String(
                "Parameter, tag = ",
                tag,
                " ",
                _number(builder.analysis_state.parameter_values[tag]),
                "\n",
            )
    return text^


def render_model(
    mut session: OpenSeesSession,
    metadata: ModelMetadata,
    subset: String,
    selected: List[Int],
    flag: Int,
    tcl: Bool = False,
) raises -> String:
    var node_tags: List[Int] = []
    var element_tags: List[Int] = []
    var indices = Dict[Int, Int]()
    if subset != "ele":
        for tag in session.builder.nodes.keys():
            if tag not in session.builder.analysis_state.removed_nodes:
                node_tags.append(tag)
        sort(node_tags)
    if subset != "node":
        for i in range(len(session.builder.input.elements)):
            var tag = session.builder.input.elements[i].id
            if tag not in session.builder.analysis_state.removed_elements:
                indices[tag] = i
                element_tags.append(tag)
        sort(element_tags)
    if len(selected):
        var filtered: List[Int] = []
        if subset == "node":
            for tag in selected:
                if tag in node_tags:
                    filtered.append(tag)
            node_tags = filtered^
        else:
            for tag in selected:
                if tag in indices:
                    filtered.append(tag)
            element_tags = filtered^

    var node_rows: List[String] = []
    var element_rows: List[String] = []
    var catalog = element_class_catalog()
    for tag in node_tags:
        if flag == 25000:
            node_rows.append(_node_json(session.builder, tag))
        else:
            node_rows.append(_node_text(session, tag, flag, tcl))
    for tag in element_tags:
        var element = session.builder.input.elements[indices[tag]].copy()
        var key = element_class_key(session.builder, element)
        var kind = element.type.copy()
        if key in catalog:
            kind = catalog[key][0].copy()
        if flag == 25000:
            element_rows.append(_element_json(session.builder, element, kind))
        else:
            element_rows.append(_element_text(session, element, kind, flag, tcl))

    var text = String()
    if subset == "" and flag == 25000:
        text = metadata.json_prefix() + _json_properties(session) + '\t"geometry": {\n'
        return (
            text
            + _rows("nodes", node_rows)
            + ",\n"
            + _rows("elements", element_rows)
            + "\n\t}\n}\n}\n"
        )
    if subset == "":
        text = _domain_text_head(session, len(node_tags))
    for row in node_rows:
        text += row
    if subset == "":
        text += String(
            "ELEMENT DATA: NumEle: ",
            len(element_tags),
            "\n\nnumComponents: ",
            len(element_tags),
            "\n",
        )
    for row in element_rows:
        text += row
    if subset == "":
        text += _domain_text_tail(session, tcl)
    return text^
