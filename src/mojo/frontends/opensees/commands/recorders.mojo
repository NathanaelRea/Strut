from .patterns import has_explicit_series
from .log_file import write_diagnostic
from .element_responses import (
    planar_beam_response,
    beam_geometry_response,
    beam_dynamic_response,
    beam_local_response,
    spatial_beam_deformation_response,
    beam_fiber_material_response,
    fiber_section_quantity,
    composite_fiber_section_quantity,
    truss_or_zero_length_response,
    canonical_uniaxial_response,
    asd_zero_length_contact_response,
    auxiliary_truss_response,
    gated_zero_length_response,
    zero_length_rocking_response,
    feap_truss_response,
    zero_length_contact_response,
    n4_material_response_name,
    inertia_truss_response,
    coupled_zero_length_response,
    two_node_link_response,
    link_material_response,
    section_truss_nested_response,
    section_truss_response,
    truss_material_output,
    zero_length_metadata,
    zero_length_nd_response,
    zero_length_nd_material_response,
    zero_length_section_response,
    zero_length_section_nested_response,
    zero_length_rayleigh_response_name,
)
from elements.beam_gt import beam_gt_response_name
from materials.uniaxial.hysteretic_sm import hysteretic_sm_response_name
from elements.actuator_channel import remote_response_name
from elements.fp_ptv_state import fp_ptv_response_name
from elements.triple_pendulum_thermal import sliding_response_name
from elements.masonry_panel import masonry_response
from ..reply import Reply
from .joint2d import inno3d_response_name, joint2d_response, joint3d_response_name
from engine_api.builder.joint2d import has_joint_center
from engine_api.builder.recorders import sample_displacement_recorders
from tag_types import RecorderTypeTag
from solver.run_case.input_types import RecorderInput
from engine_api.case_builder import CaseBuilder
from engine_api.builder.recorders import (
    add_node_recorder,
    add_element_recorder,
    add_drift_recorder,
    has_beam_fiber_section,
)
from ..args import CommandArgs, element_response_coordinate, element_response_index, expect, require


def _has_asd_quad_fiber(s: CaseBuilder, tag: Int, rec: RecorderInput) raises -> Bool:
    # ASDShellQ4 and LayeredShellFiberSection return no response for
    # out-of-range selectors. Filter these before planning the sampler.
    if not 0 <= rec.integration_point < 4:
        return False
    for element in s.input.elements:
        if element.id != tag:
            continue
        for section in s.input.sections:
            if section.id != element.section:
                continue
            if section.type == "PlateFiber":
                return 1 <= rec.shell_fiber <= 5
            if (
                section.type != "LayeredShellSection"
                or not 1 <= rec.shell_fiber <= section.shell_layer_count
            ):
                return False
            ref layer = s.input.shell_layers[section.shell_layer_offset + rec.shell_fiber - 1]
            for material in s.input.materials:
                if material.id == layer.material and material.nd_material:
                    require(
                        material.type == "ElasticIsotropic" and not material.isotropic_3d,
                        "ASDShellQ4 recorder fiber material",
                    )
                    return True
            return False
        break
    return False


def empty_element_recorder(
    mut s: CaseBuilder, var rec: RecorderInput, element: Int, echo_time: Bool, python: Bool
) -> Reply:
    if echo_time and python:
        rec.type_tag = RecorderTypeTag.SessionTime
        s.input.recorders.append(rec^)
    else:
        rec.type_tag = RecorderTypeTag.ContinuumResponse
        rec.continuum_response = "recorderTime" if echo_time else "empty"
        add_element_recorder(s, rec, element, [], None)
    return Reply()


def empty_tcl_element_recorder(mut s: CaseBuilder, var rec: RecorderInput) -> Reply:
    rec.type_tag = RecorderTypeTag.SessionTime
    rec.start_stage = len(s.input.stages)
    s.input.recorders.append(rec^)
    return Reply()


def collect_ids[A: CommandArgs](args: A, var i: Int, n: Int) -> List[Int]:
    var ids: List[Int] = []
    while i < n:
        try:
            ids.append(args.integer_token(i))
        except:
            break
        i += 1
    return ids^


def _recorder_series_tag(s: CaseBuilder, tag: Int) raises -> Int:
    if tag == 0 or tag == -1:
        return -1
    if has_explicit_series(s, tag):
        return tag
    write_diagnostic(
        String("TimeSeries *getTimeSeries(int tag) - none found with tag: ", tag, "\n")
    )
    # The reference stores a null series when registration cannot find the tag.
    return -1


def output_stem(path: String) -> String:
    var start = 0
    var dot = 0
    var first_non_dot = -1
    var bytes = path.as_bytes()
    for i in range(len(bytes)):
        if bytes[i] == 47:
            start = i + 1
            dot = start
            first_non_dot = -1
        elif bytes[i] == 46:
            dot = i
        elif first_non_dot < 0:
            first_non_dot = i
    var stop = len(bytes)
    if first_non_dot >= start and first_non_dot < dot and dot < stop - 1:
        stop = dot
    return String(StringSlice(unsafe_from_utf8=bytes[start:stop]))


def quad_field_response(kind: String) -> String:
    if kind in ["stress", "stresses"]:
        return "stress"
    if kind in ["strain", "strains"]:
        return "strain"
    if kind in ["stressAtNodes", "stressesAtNodes"]:
        return "stressAtNodes"
    return ""


def solid_points(kind: String) -> Int:
    if kind == "tri6n":
        return 3
    if kind in ["SSPbrick", "SSPbrickUP", "SSPquad", "SSPquadUP", "FourNodeTetrahedron"]:
        return 1
    if kind in ["stdBrick", "bbarBrick", "bbarBrickWithSensitivity", "brickUP", "bbarBrickUP"]:
        return 8
    if kind in ["quad8n", "quad9n", "nineNodeMixedQuad", "9_4_QuadUP"]:
        return 9
    if kind in ["20_8_BrickUP", "20NodeBrick"]:
        return 27
    if kind in [
        "enhancedQuad",
        "bbarQuad",
        "quad3d",
        "fourNodeQuad",
        "quadWithSensitivity",
        "quad",
        "quadUP",
        "bbarQuadUP",
        "TenNodeTetrahedron",
    ]:
        return 4
    return 0


def asd_material_response[
    A: CommandArgs
](mut rec: RecorderInput, args: A, first: Int, n: Int) raises -> Bool:
    var requested = args.word(first)
    var canonical = String("")
    for name in [
        "damage",
        "equivalentPlasticStrain",
        "equivalentTotalStrain",
        "crackWidth",
        "crackPattern",
        "crushPattern",
        "crackInfo",
        "crushInfo",
        "crackStrain",
        "crushStrain",
        "implexError",
        "time",
    ]:
        if name.lower() == requested.lower():
            canonical = name
            break
    if requested == "cw":
        canonical = "crackWidth"
    elif requested in ["Te", "Ts", "Tq", "Ce", "Cs", "Cq"]:
        canonical = requested
    if canonical == "":
        return False
    var count = n - first - 1
    if canonical in ["crackInfo", "crushInfo"]:
        require(count == 3, "ASDConcrete3D recorder direction")
        for i in range(3):
            rec.material_response_args[i] = args.number_token(first + 1 + i)
    elif canonical in ["crackStrain", "crushStrain"]:
        require(
            count == 2 and args.word(first + 1) == "-lchRef",
            "ASDConcrete3D recorder reference length",
        )
        rec.material_response_args[0] = args.number_token(first + 2)
    elif (
        canonical in ["damage", "equivalentPlasticStrain", "equivalentTotalStrain", "crackWidth"]
        and count == 1
        and args.word(first + 1) == "-avg"
    ):
        rec.material_response_average = True
    else:
        require(count == 0, "ASDConcrete3D recorder response arguments")
    rec.type_tag = RecorderTypeTag.QuadState
    rec.material_response = canonical
    return True


def continuum_response[
    A: CommandArgs
](
    mut rec: RecorderInput,
    kinds: List[String],
    cap_plasticity: Bool,
    args: A,
    i: Int,
    n: Int,
    text_point_selector: Bool = False,
) raises -> Bool:
    var kind = args.word(i)
    var response = kind
    var point = 1
    var shell = len(kinds) > 0
    var ssp = True
    var ssp_quad_up = len(kinds) > 0
    var stress_at_all_points = len(kinds) > 0
    var all_mefi = len(kinds) > 0
    var all_standard_quad = len(kinds) > 0
    for element_kind in kinds:
        shell = shell and element_kind in [
            "shell",
            "ShellMITC4Thermal",
            "ShellMITC9",
            "ShellDKGT",
            "ShellDKGQ",
            "ShellNLDKGT",
            "ShellNLDKGQ",
            "ShellNLDKGQThermal",
            "ShellNLDKGTThermal",
            "ASDShellT3",
            "ASDShellQ4",
        ]
        ssp = ssp and element_kind in ["SSPbrick", "SSPbrickUP", "SSPquad", "SSPquadUP"]
        ssp_quad_up = ssp_quad_up and element_kind == "SSPquadUP"
        stress_at_all_points = stress_at_all_points and element_kind in [
            "20NodeBrick",
            "quadWithSensitivity",
            "bbarBrickWithSensitivity",
        ]
        all_mefi = all_mefi and element_kind == "MEFI"
        all_standard_quad = all_standard_quad and element_kind in ["fourNodeQuad", "quad"]
    var quad_field = quad_field_response(kind) if all_standard_quad else ""
    if shell and kind in ["stresses", "strains"]:
        require("ShellMITC9" not in kinds, "ShellMITC9 recorder requires an integration point")
        point = 0
    elif quad_field != "":
        point = 0
        response = "strain" if quad_field == "strain" else "stress"
        rec.continuum_response = quad_field
    elif stress_at_all_points and kind == "stresses":
        point = 0
    elif all_mefi and kind.lower() in ["stress", "stresses", "strain", "strains"]:
        response = kind.lower()
        point = 0
    elif (
        all_mefi
        and kind.lower() in ["material", "integrpoint", "rcpanel", "rc_panel"]
        and n - i == 3
    ):
        point = args.integer_token(i + 1)
        require(point >= 1, "MEFI material recorder requires a positive fiber index")
        var quantity = args.word(i + 2)
        require(
            quantity in ["force", "forces", "deformation", "deformations"], "MEFI section response"
        )
        response = "stress" if quantity in ["force", "forces"] else "strain"
    elif (
        shell
        and kind in ["material", "Material", "section"]
        and n - i == 3
        and args.word(i + 2) in ["force", "forces", "deformation", "deformations"]
    ):
        point = args.integer_token(i + 1)
        for element_kind in kinds:
            var limit = (
                9 if element_kind == "ShellMITC9" else 3 if element_kind == "ASDShellT3" else 4
            )
            require(1 <= point <= limit, element_kind + " recorder Gauss point")
        response = "stresses" if args.word(i + 2) in ["force", "forces"] else "strains"
    elif (
        shell
        and kind in ["material", "Material", "section"]
        and n - i == 5
        and args.word(i + 2) in ["fiber", "Fiber"]
        and args.word(i + 4) in ["stress", "strain"]
    ):
        point = args.integer_token(i + 1)
        rec.shell_fiber = args.integer_token(i + 3)
        require(1 <= point <= 27 and rec.shell_fiber >= 1, "shell recorder point and fiber")
        response = args.word(i + 4)
    elif kind in ["material", "integrPoint"] and n - i >= 3:
        point = element_response_index(args, i + 1) if text_point_selector else args.integer_token(
            i + 1
        )
        response = args.word(i + 2)
        if not text_point_selector:
            require(point >= 1, "solid recorder integration point")
            for element_kind in kinds:
                require(
                    point <= solid_points(element_kind),
                    "solid recorder integration point for " + element_kind,
                )
        if asd_material_response(rec, args, i + 2, n):
            rec.integration_point = point - 1
            return True
        require(n - i in [3, 4], "solid recorder response arguments")
    elif ssp_quad_up and kind in ["stress2D3", "strain2D3"]:
        response = "stress" if kind == "stress2D3" else "strain"
        if response == "stress":
            rec.stress_components = 3
    elif not (ssp and kind in ["stress", "stresses", "strain", "strains", "pressure"]):
        return False
    if response in ["stress", "stresses"]:
        rec.type_tag = RecorderTypeTag.QuadStress
        if n - i == 4 and kind in ["material", "integrPoint"]:
            rec.stress_components = args.integer_token(i + 3)
    elif response in ["strain", "strains"]:
        rec.type_tag = RecorderTypeTag.QuadStrain
    elif response in ["state", "pressure"]:
        rec.type_tag = RecorderTypeTag.QuadState
    elif (
        n - i == 3
        and kind in ["material", "integrPoint"]
        and response in ["strain33", "Strain33", "plasticStrainDev", "plasticStrainDevs"]
    ):
        rec.type_tag = RecorderTypeTag.ContinuumResponse
        rec.continuum_response = "simplifiedJ2"
        rec.continuum_material_response = response
    elif (
        cap_plasticity
        and n - i == 3
        and kind in ["material", "integrPoint"]
        and response
        in [
            "tangent",
            "Tangent",
            "plasticStrain",
            "plasticStrains",
            "k",
            "stress_and_k",
        ]
    ):
        rec.type_tag = RecorderTypeTag.ContinuumResponse
        rec.continuum_response = "capPlasticity"
        rec.continuum_material_response = response
    else:
        require(False, "solid recorder response " + response)
    rec.integration_point = point - 1
    return True


def joint_response[A: CommandArgs](mut rec: RecorderInput, args: A, i: Int, n: Int) raises -> Bool:
    var name = args.word(i)
    var kind = name.lower()
    if kind == "externaldisplacement":
        rec.continuum_response = "externalDisplacement"
    elif kind == "internaldisplacement":
        rec.continuum_response = "internalDisplacement"
    elif kind == "deformation":
        rec.continuum_response = "deformation"
    else:
        var springs = [
            "node1barslipl",
            "node1barslipr",
            "node1interfaceshear",
            "node2barslipb",
            "node2barslipt",
            "node2interfaceshear",
            "node3barslipl",
            "node3barslipr",
            "node3interfaceshear",
            "node4barslipb",
            "node4barslipt",
            "node4interfaceshear",
            "shearpanel",
        ]
        for index in range(len(springs)):
            if kind == springs[index]:
                require(n - i == 2, "beamColumnJoint spring recorder response form")
                rec.continuum_material_response = args.word(i + 1)
                rec.continuum_response = name
                rec.integration_point = index
                break
    if rec.continuum_response == "":
        return False
    rec.type_tag = RecorderTypeTag.ContinuumResponse
    return True


def handle[
    A: CommandArgs
](mut s: CaseBuilder, command: String, args: A, python: Bool = False) raises -> Reply:
    var n = args.count()
    if command == "record":
        require(n == 1, "record options")
        sample_displacement_recorders(s)
        return Reply()
    expect(n >= 2, "recorder type is required")
    var family = args.word(1)
    if family in ["display", "plot", "plotDifferent"]:
        return Reply()
    var path = String("")
    var echo_time = False
    var xml_output = False
    var delta = 0.0
    var series = -1
    var dof_series: List[Int] = []
    var perp: Optional[Int] = None
    var nodes: List[Int] = []
    var elements: List[Int] = []
    var explicit_elements = False
    var dofs: List[Int] = []
    var i_nodes: List[Int] = []
    var j_nodes: List[Int] = []
    var i = 2
    while i < n:
        var flag = args.word(i)
        if not flag.startswith("-") or (family == "Element" and flag == "-material"):
            break
        i += 1
        if flag in ["-time", "-load"]:
            echo_time = True
            continue
        if flag in ["-closeOnWrite", "-wipe"]:
            continue
        if flag in ["-node", "-nodes"]:
            if i < n and args.token(i) == "all":
                nodes = []
                for id in s.nodes.keys():
                    nodes.append(id)
                sort(nodes)
                i += 1
            else:
                nodes = collect_ids(args, i, n)
                i += len(nodes)
        elif flag == "-ele":
            elements = collect_ids(args, i, n)
            explicit_elements = True
            i += len(elements)
        elif flag == "-region":
            require(i < n, "recorder -region requires a tag")
            var tag = args.integer(i)
            require(tag in s.analysis_state.regions, "unknown recorder region " + String(tag))
            nodes = s.analysis_state.regions[tag][0].copy()
            elements = s.analysis_state.regions[tag][1].copy()
            explicit_elements = True
            i += 1
        elif flag == "-dof":
            dofs = collect_ids(args, i, n)
            i += len(dofs)
        elif flag == "-iNode":
            i_nodes = collect_ids(args, i, n)
            i += len(i_nodes)
        elif flag == "-jNode":
            j_nodes = collect_ids(args, i, n)
            i += len(j_nodes)
        elif flag in ["-nodeRange", "-eleRange"]:
            expect(i + 1 < n, flag + " expects two tags")
            var first = args.integer_token(i)
            var last = args.integer_token(i + 1)
            if flag == "-nodeRange":
                nodes = []
                for id in s.nodes.keys():
                    if min(first, last) <= id <= max(first, last):
                        nodes.append(id)
                sort(nodes)
            else:
                elements = []
                explicit_elements = True
                for element in s.input.elements:
                    if first <= element.id <= last:
                        elements.append(element.id)
                sort(elements)
            i += 2
        else:
            require(
                flag in ["-file", "-xml", "-precision", "-dT", "-timeSeries", "-perpDirn"],
                family + " recorder flag " + flag,
            )
            expect(i < n, flag + " expects a value")
            if flag in ["-file", "-xml"]:
                path = args.word(i)
                xml_output = flag == "-xml"
            elif flag == "-precision":
                _ = args.integer_token(i)
            elif flag == "-dT":
                delta = args.number(i)
            elif flag == "-timeSeries":
                if python and family == "Node":
                    dof_series = collect_ids(args, i, n)
                    expect(len(dof_series) > 0, "-timeSeries expects series tags")
                    i += len(dof_series)
                    continue
                series = args.integer_token(i)
            else:
                perp = args.integer_token(i)
            i += 1

    expect(path != "", "recorder requires -file")
    require(python or not xml_output or family in ["Node", "Element"], "Tcl -xml recorder type")
    var rec = RecorderInput()
    rec.output = output_stem(path)
    if family == "Drift":
        expect(
            len(i_nodes) > 0 and len(i_nodes) == len(j_nodes) and Bool(perp),
            "Drift recorder requires paired nodes and -perpDirn",
        )
        var dof = dofs[0] if len(dofs) else 0
        for index in range(len(i_nodes)):
            add_drift_recorder(s, rec.output, i_nodes[index], j_nodes[index], dof, perp.value())
        return Reply()
    expect(i < n, family + " recorder response is required")
    var response = args.word(i)
    if family == "Node" or family == "EnvelopeNode":
        if family == "Node":
            if response == "eigen" or response.startswith("eigen "):
                return Reply()
            rec.delta_t = delta
            if response == "disp":
                rec.type_tag = RecorderTypeTag.NodeDisplacement
            elif response == "vel":
                rec.type_tag = RecorderTypeTag.NodeVelocity
            elif response == "accel":
                rec.type_tag = RecorderTypeTag.NodeAcceleration
        else:
            expect(
                len(nodes) > 0 and len(dofs) > 0, "EnvelopeNode recorder requires -node and -dof"
            )
            if response == "disp":
                rec.type_tag = RecorderTypeTag.EnvelopeNodeDisplacement
            elif response == "accel":
                rec.type_tag = RecorderTypeTag.EnvelopeNodeAcceleration
        if response == "reaction" and (family == "Node" or not python):
            rec.type_tag = RecorderTypeTag.NodeReaction
        elif not python:
            if response in [
                "reactionIncInertia",
                "reactionInclInertia",
                "reactionIncludingInertia",
            ]:
                rec.type_tag = RecorderTypeTag.NodeReaction
                rec.node_reaction_flag = 1
            elif response in ["rayleighForces", "rayleighDampingForces"]:
                rec.type_tag = RecorderTypeTag.NodeReaction
                rec.node_reaction_flag = 2
            elif family == "Node" and response == "nodalRayleighForces":
                rec.type_tag = RecorderTypeTag.NodeReaction
                rec.node_reaction_flag = -1
        require(rec.type_tag != RecorderTypeTag.Unknown, family + " recorder response " + response)
        if rec.type_tag == RecorderTypeTag.NodeReaction:
            rec.delta_t = delta
        if len(dof_series):
            for j in range(len(dof_series)):
                dof_series[j] = _recorder_series_tag(s, dof_series[j])
        else:
            series = _recorder_series_tag(s, series)
        var kinematic = response in ["disp", "vel", "accel"]
        if kinematic:
            rec.time_series_tag = series
            expect(
                len(dof_series) == 0 or len(dof_series) == len(dofs),
                "Node recorder requires one time series tag per requested DOF",
            )
        for node in nodes:
            var joint_center = has_joint_center(s, node)
            if joint_center:
                for dof in dofs:
                    require(dof <= 3, "Joint2D center recorder DOF above three")
            if family == "EnvelopeNode" or node in s.nodes or joint_center:
                if kinematic and len(dof_series):
                    for j in range(len(dofs)):
                        rec.time_series_tag = dof_series[j]
                        add_node_recorder(s, rec, node, [dofs[j]])
                else:
                    add_node_recorder(s, rec, node, dofs)
        return Reply()

    require(family in ["Element", "EnvelopeElement"], "recorder type " + family)
    var selected: List[Int] = []
    var kinds: List[String] = []
    var all_surface_contact = True
    var all_pile_toe = True
    var all_absorbing = True
    var all_contact = True
    var all_beam_contact_3d = True
    var all_penalty_beam_contact = True
    var all_simple_contact = True
    var all_asd_contact = True
    var all_beam_column_joint = True
    var all_joint2d = True
    var all_wheel_rail = True
    var all_beam_gt = True
    var all_rocking_bc = True
    var all_remote_response = True
    var remote_response = String()
    var all_inno3d = True
    var all_joint3d = True
    var all_zero_length = True
    var all_zero_length_nd = True
    var zero_length_nd_has_spring: List[Bool] = []
    var all_mvlem = True
    var all_mvlem_3d = True
    var all_component = True
    var all_planar_integrated = True
    var all_axial_equilibrium = True
    var all_vertical_gate = True
    var all_inelastic_ys = True
    var all_gradient = True
    var all_elastic_warping = True
    var all_gnl = True
    var all_quad_beam_embed = True
    var all_masonry = True
    var any_masonry_3d = False
    var all_lehigh = True
    var all_sfi = True
    var any_multi_fp = False
    var all_corot_trusses = True
    var all_corot_truss2 = True
    var all_truss2 = True
    var all_zero_length_contacts = True
    var all_feap_truss = True
    var all_coupled_zero_lengths = True
    var all_two_node_links = True
    var link_material_counts: List[Int] = []
    var all_zero_length_sections = True
    var all_section_trusses = True
    var all_corotational_section_trusses = True
    var all_axial = True
    var all_uniaxial_material = True
    var all_section_links = True
    var all_multiple_springs = True
    var all_tpb = True
    var all_n4_biaxial = True
    var all_yamamoto_hdr = True
    var all_triple_x = True
    var all_fp_ptv = True
    var all_tfp = True
    var all_bw_mod = True
    var all_matrix_links = True
    var all_kikuchi = True
    var all_end_contact = True
    var all_rocking = True
    var all_interaction = True
    var all_inertia_truss = True
    var all_fiber_overlay = True
    var all_wave_without_response = True
    var beam_section_elements: List[Int] = []
    var cap_materials: List[Int] = []
    for material in s.input.materials:
        if material.cap_plasticity:
            cap_materials.append(material.id)
    var all_cap_plasticity = len(cap_materials) > 0
    for id in elements:
        for element in s.input.elements:
            if element.id == id:
                selected.append(id)
                if len(element.beam_section_tags):
                    beam_section_elements.append(id)
                all_cap_plasticity = all_cap_plasticity and element.material in cap_materials
                all_wave_without_response = all_wave_without_response and element.type in [
                    "AC3D8",
                    "ASI3D8",
                    "AV3D4",
                    "VS3D4",
                ]
                kinds.append(element.type)
                all_contact = all_contact and element.type in ["BeamContact2D", "BeamContact2Dp"]
                all_beam_contact_3d = all_beam_contact_3d and element.type in [
                    "BeamContact3D",
                    "BeamContact3Dp",
                ]
                all_penalty_beam_contact = (
                    all_penalty_beam_contact and element.type == "BeamContact2Dp"
                )
                all_simple_contact = all_simple_contact and element.type in [
                    "SimpleContact2D",
                    "SimpleContact3D",
                ]
                all_surface_contact = all_surface_contact and element.type in [
                    "zeroLengthContactNTS2D",
                    "zeroLengthInterface2D",
                ]
                all_pile_toe = all_pile_toe and element.type == "PileToe3D"
                all_asd_contact = all_asd_contact and element.type == "zeroLengthContactASDimplex"
                all_beam_column_joint = all_beam_column_joint and element.type == "beamColumnJoint"
                all_joint2d = all_joint2d and element.type == "Joint2D"
                var remote_kind = "actuator" if element.actuator else element.type
                remote_response = remote_response_name(remote_kind, response)
                all_remote_response = all_remote_response and remote_response != ""
                all_rocking_bc = all_rocking_bc and Bool(element.rocking_bc)
                all_beam_gt = all_beam_gt and Bool(element.beam_gt)
                all_wheel_rail = all_wheel_rail and Bool(element.wheel_rail)
                all_inno3d = all_inno3d and element.type == "Inno3DPnPJoint"
                all_joint3d = all_joint3d and element.type == "Joint3D"
                all_vertical_gate = all_vertical_gate and Bool(element.vertical_gate)
                all_zero_length = all_zero_length and element.type in [
                    "zeroLength",
                    "ZeroLengthVG_HG",
                ]
                all_zero_length_nd = all_zero_length_nd and element.type == "zeroLengthND"
                zero_length_nd_has_spring.append(element.material_1 >= 0)
                all_mvlem = all_mvlem and element.type == "MVLEM"
                all_mvlem_3d = all_mvlem_3d and element.type == "MVLEM_3D"
                all_quad_beam_embed = all_quad_beam_embed and element.type == "QuadBeamEmbedContact"
                all_masonry = all_masonry and element.type in ["MasonPan12", "MasonPan3D"]
                any_masonry_3d = any_masonry_3d or element.type == "MasonPan3D"
                all_lehigh = all_lehigh and element.type == "LehighJoint2D"
                all_axial_equilibrium = all_axial_equilibrium and Bool(element.axial_equilibrium)
                all_gnl = all_gnl and element.type == "elastic2dGNL"
                all_component = all_component and element.type == "componentElement2d"
                all_planar_integrated = all_planar_integrated and element.type in [
                    "timoshenkoBeamColumn2d",
                    "dispBeamColumnNL2d",
                ]
                all_inelastic_ys = all_inelastic_ys and Bool(element.inelastic_ys_beam)
                all_gradient = all_gradient and Bool(element.gradient_beam)
                all_elastic_warping = all_elastic_warping and element.type in [
                    "elasticForceBeamColumnWarping",
                    "forceBeamColumnWarping",
                ]
                all_sfi = all_sfi and element.type in [
                    "SFI_MVLEM",
                    "E_SFI",
                    "SFI_MVLEM_3D",
                    "E_SFI_MVLEM_3D",
                ]
                all_absorbing = all_absorbing and element.type in [
                    "ASDAbsorbingBoundary2D",
                    "ASDAbsorbingBoundary3D",
                ]
                any_multi_fp = any_multi_fp or element.type == "MultiFP2d"
                all_corot_trusses = (
                    all_corot_trusses and element.type == "corotTruss" and not element.actuator
                )
                all_corot_truss2 = (
                    all_corot_truss2 and element.type == "corotTruss" and Bool(element.truss_aux)
                )
                all_truss2 = all_truss2 and element.type == "truss" and Bool(element.truss_aux)
                all_zero_length_contacts = all_zero_length_contacts and element.type in [
                    "zeroLengthContact2D",
                    "zeroLengthContact3D",
                    "zeroLengthContactNTS2D",
                    "zeroLengthInterface2D",
                    "zeroLengthImpact3D",
                ]
                all_feap_truss = all_feap_truss and element.type == "fTruss"
                all_coupled_zero_lengths = (
                    all_coupled_zero_lengths and element.type == "CoupledZeroLength"
                )
                all_two_node_links = all_two_node_links and element.type == "twoNodeLink"
                link_material_counts.append(element.material_count)
                all_zero_length_sections = (
                    all_zero_length_sections and element.type == "zeroLengthSection"
                )
                all_section_trusses = (
                    all_section_trusses
                    and element.type in ["truss", "corotTruss"]
                    and element.section >= 0
                )
                all_corotational_section_trusses = (
                    all_corotational_section_trusses
                    and element.type == "corotTruss"
                    and element.section >= 0
                )
                all_axial = all_axial and element.type in ["truss", "corotTruss"]
                all_uniaxial_material = all_uniaxial_material and element.type in [
                    "truss",
                    "corotTruss",
                    "zeroLength",
                    "twoNodeLink",
                ]
                all_section_links = all_section_links and element.type == "twoNodeLinkSection"
                all_multiple_springs = all_multiple_springs and element.spring_count > 0
                all_tpb = all_tpb and element.type == "TPB1D"
                all_n4_biaxial = all_n4_biaxial and element.type == "N4BiaxialTruss"
                all_triple_x = all_triple_x and element.type == "TripleFrictionPendulumX"
                all_fp_ptv = all_fp_ptv and Bool(element.fp_ptv)
                all_tfp = all_tfp and Bool(element.tfp)
                all_bw_mod = all_bw_mod and Bool(element.bouc_wen_mod)
                all_yamamoto_hdr = all_yamamoto_hdr and Bool(element.yamamoto_hdr)
                all_matrix_links = all_matrix_links and element.type in [
                    "linearElasticSpring",
                    "inerter",
                ]
                all_kikuchi = all_kikuchi and Bool(element.kikuchi)
                all_end_contact = all_end_contact and Bool(element.end_contact)
                all_rocking = all_rocking and Bool(element.rocking)
                all_interaction = all_interaction and element.type == "dispBeamColumnInt"
                all_inertia_truss = all_inertia_truss and element.type == "InertiaTruss"
                all_fiber_overlay = all_fiber_overlay and element.type in [
                    "Quad4FiberOverlay",
                    "Brick8FiberOverlay",
                ]
                break
    if len(selected) > 0 and all_wave_without_response:
        return Reply()
    var text_point_selector = (
        family == "Element"
        and not xml_output
        and response in ["material", "integrPoint"]
        and n - i >= 3
        and len(kinds) > 0
    )
    for kind in kinds:
        text_point_selector = text_point_selector and solid_points(kind) > 0 and kind != "MEFI"
    if family == "Element" and len(kinds) > 0 and (all_section_trusses or all_zero_length_sections):
        var resolved = String("")
        if response == "section" and (n - i == 2 or (n - i == 3 and args.token(i + 1) == "1")):
            var quantity = args.word(n - 1)
            resolved = zero_length_section_nested_response(
                quantity
            ) if all_zero_length_sections else section_truss_nested_response(quantity)
        elif n - i == 1:
            resolved = zero_length_section_response(
                response
            ) if all_zero_length_sections else section_truss_response(
                response, all_corotational_section_trusses
            )
        if resolved == "":
            if echo_time:
                rec.delta_t = delta
                if python:
                    rec.type_tag = RecorderTypeTag.SessionTime
                    s.input.recorders.append(rec^)
                else:
                    rec.type_tag = RecorderTypeTag.ContinuumResponse
                    rec.continuum_response = "recorderTime"
                    add_element_recorder(s, rec, selected[0], [], None)
            return Reply()
        response = resolved^
    if (
        family == "Element"
        and len(selected) > 0
        and all_n4_biaxial
        and response in ["material", "-material"]
    ):
        var valid = n - i == 2 or (n - i == 3 and args.token(i + 1) == "1")
        if not valid or n4_material_response_name(args.word(n - 1)) == "":
            if echo_time:
                rec.delta_t = delta
                if python:
                    rec.type_tag = RecorderTypeTag.SessionTime
                    s.input.recorders.append(rec^)
                else:
                    rec.type_tag = RecorderTypeTag.ContinuumResponse
                    rec.continuum_response = "recorderTime"
                    add_element_recorder(s, rec, selected[0], [], None)
            return Reply()
    if family == "Element" and len(kinds) > 0 and all_vertical_gate and n - i != 1:
        if response != "material" or n - i != 3 or link_material_response(args.word(n - 1)) == "":
            if echo_time:
                rec.delta_t = delta
                if python:
                    rec.type_tag = RecorderTypeTag.SessionTime
                    s.input.recorders.append(rec^)
                else:
                    rec.type_tag = RecorderTypeTag.ContinuumResponse
                    rec.continuum_response = "recorderTime"
                    add_element_recorder(s, rec, selected[0], [], None)
            return Reply()
    if family == "Element" and n - i == 1 and len(kinds) > 0:
        var resolved = planar_beam_response(kinds[0], response)
        if all_corot_trusses or kinds[0] in ["truss", "zeroLength"]:
            resolved = truss_or_zero_length_response(kinds[0], response)
        if all_vertical_gate:
            resolved = Optional(gated_zero_length_response(response))
        elif all_rocking:
            resolved = Optional(zero_length_rocking_response(response))
        elif all_asd_contact:
            resolved = Optional(asd_zero_length_contact_response(response))
        elif all_zero_length_contacts:
            resolved = Optional(
                zero_length_contact_response(
                    response, kinds[0] not in ["zeroLengthContact3D", "zeroLengthImpact3D"]
                )
            )
        elif all_feap_truss:
            resolved = Optional(feap_truss_response(response))
        elif all_inertia_truss:
            resolved = Optional(inertia_truss_response(response))
        elif all_truss2 or all_corot_truss2 or all_n4_biaxial:
            resolved = Optional(auxiliary_truss_response(response, all_corot_truss2))
        elif all_zero_length_nd:
            resolved = Optional(zero_length_nd_response(response))
        elif all_coupled_zero_lengths:
            resolved = Optional(coupled_zero_length_response(response))
        elif all_two_node_links:
            resolved = Optional(two_node_link_response(response))
        if resolved:
            var unanimous = True
            for kind in kinds:
                var candidate = planar_beam_response(kind, response)
                if all_corot_trusses or kind in ["truss", "zeroLength"]:
                    candidate = truss_or_zero_length_response(kind, response)
                if all_vertical_gate:
                    candidate = Optional(gated_zero_length_response(response))
                elif all_rocking:
                    candidate = Optional(zero_length_rocking_response(response))
                elif all_asd_contact:
                    candidate = Optional(asd_zero_length_contact_response(response))
                elif all_zero_length_contacts:
                    candidate = Optional(
                        zero_length_contact_response(
                            response, kind not in ["zeroLengthContact3D", "zeroLengthImpact3D"]
                        )
                    )
                elif all_feap_truss:
                    candidate = Optional(feap_truss_response(response))
                elif all_inertia_truss:
                    candidate = Optional(inertia_truss_response(response))
                elif all_truss2 or all_corot_truss2 or all_n4_biaxial:
                    candidate = Optional(auxiliary_truss_response(response, all_corot_truss2))
                elif all_zero_length_nd:
                    candidate = Optional(zero_length_nd_response(response))
                elif all_coupled_zero_lengths:
                    candidate = Optional(coupled_zero_length_response(response))
                elif all_two_node_links:
                    candidate = Optional(two_node_link_response(response))
                unanimous = unanimous and Bool(candidate) and candidate.value() == resolved.value()
            if unanimous:
                response = resolved.value()
                if response == "":
                    if echo_time:
                        rec.delta_t = delta
                        if python:
                            rec.type_tag = RecorderTypeTag.SessionTime
                            s.input.recorders.append(rec^)
                        else:
                            rec.type_tag = RecorderTypeTag.ContinuumResponse
                            rec.continuum_response = "recorderTime"
                            add_element_recorder(s, rec, selected[0], [], None)
                    return Reply()
    if family == "Element" and response in ["sectionTags", "sectionDisplacements"]:
        var added = False
        for j in range(len(selected)):
            if selected[j] not in beam_section_elements:
                continue
            var resolved = beam_geometry_response(
                kinds[j], response, args.token(i + 1) if i + 1 < n else String("")
            )
            if not resolved:
                continue
            added = True
            rec.continuum_response = resolved.value()
            if response == "sectionTags":
                rec.type_tag = RecorderTypeTag.ContinuumResponse
                add_element_recorder(s, rec, selected[j], [], None)
            else:
                rec.type_tag = RecorderTypeTag.SectionDeformation
                add_element_recorder(s, rec, selected[j], [], 0)
        if not added and len(selected):
            return empty_element_recorder(s, rec^, selected[0], echo_time, python)
        return Reply()
    if family == "Element" and len(kinds) > 0 and (n - i == 1 or response == "cbdiDisplacements"):
        var geometry_response = beam_geometry_response(kinds[0], response)
        if not geometry_response:
            geometry_response = beam_dynamic_response(kinds[0], response)
        if not geometry_response:
            geometry_response = beam_local_response(kinds[0], response)
        if not geometry_response:
            geometry_response = spatial_beam_deformation_response(kinds[0], response)
        if geometry_response:
            var unanimous = True
            for kind in kinds:
                var candidate = beam_geometry_response(kind, response)
                if not candidate:
                    candidate = beam_dynamic_response(kind, response)
                if not candidate:
                    candidate = beam_local_response(kind, response)
                if not candidate:
                    candidate = spatial_beam_deformation_response(kind, response)
                unanimous = (
                    unanimous and Bool(candidate) and candidate.value() == geometry_response.value()
                )
            if unanimous:
                response = geometry_response.value()
                if response == "":
                    return Reply()
    var filter_material_points = False
    var filter_link_material_points = False
    var filter_zero_length_nd_springs = False
    var section: Optional[Int] = None
    if family == "EnvelopeElement":
        if response in ["force", "forces"]:
            rec.type_tag = RecorderTypeTag.EnvelopeElementForce
        elif response == "localForce":
            rec.type_tag = RecorderTypeTag.EnvelopeElementLocalForce
        dofs = []
    else:
        rec.delta_t = delta
        var contact = response
        if contact.endswith("s"):
            contact = String(
                StringSlice(unsafe_from_utf8=response.as_bytes()[: response.byte_length() - 1])
            )
        var asd_response = response
        if n - i == 3 and response in ["material", "integrPoint"] and args.token(i + 1) == "1":
            asd_response = args.word(i + 2)
        if all_zero_length_contacts and response.startswith("contact "):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif all_feap_truss and response.startswith("fTruss "):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif (all_section_trusses and response.startswith("truss section ")) or (
            all_zero_length_sections and response.startswith("zeroLengthSection ")
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif all_two_node_links and response.startswith("twoNodeLink "):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif (
            len(selected) > 0
            and all_coupled_zero_lengths
            and response == "material"
            and n - i == 2
            and link_material_response(args.word(i + 1)) != ""
        ):
            rec.integration_point = 1
            rec.type_tag = RecorderTypeTag.ElementBasicForce
            rec.material_stress = True
            rec.material_response = "link material " + link_material_response(args.word(i + 1))
        elif (
            len(selected) > 0
            and (all_two_node_links or all_vertical_gate)
            and response == "material"
            and n - i == 3
            and link_material_response(args.word(n - 1)) != ""
        ):
            try:
                rec.integration_point = args.integer(i + 1)
            except:
                rec.integration_point = 0
            filter_link_material_points = True
            rec.type_tag = RecorderTypeTag.ElementBasicForce
            rec.material_stress = True
            rec.material_response = "link material " + link_material_response(args.word(n - 1))
        elif (
            len(selected) > 0 and all_absorbing and asd_response in ["stage", "G", "v", "rho", "E"]
        ):
            rec.type_tag = RecorderTypeTag.ASDResponse
            rec.asd_response = asd_response^
            dofs = []
        elif len(selected) > 0 and all_quad_beam_embed:
            if response not in [
                "beamForce",
                "beamForces",
                "solidForce",
                "solidForces",
                "Force",
                "Forces",
                "stress",
                "stresses",
            ]:
                return Reply()
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif (
            python
            and len(selected) > 0
            and all_zero_length
            and response == "material"
            and n - i == 3
            and args.word(i + 2) == "stressStrain"
        ):
            rec.integration_point = args.integer(i + 1)
            expect(rec.integration_point > 0, "material recorder index must be positive")
            rec.type_tag = RecorderTypeTag.ElementMaterialStressStrain
            dofs = []
        elif (
            len(selected) > 0
            and all_zero_length
            and response == "material"
            and n - i == 3
            and args.word(i + 2)
            in [
                "stress",
                "strain",
                "tangent",
                "stressStrain",
                "stressANDstrain",
                "stressAndStrain",
                "stressStrainTangent",
                "stressANDstrainANDtangent",
                "plasticStrain",
            ]
        ):
            rec.integration_point = args.integer(i + 1)
            expect(rec.integration_point > 0, "material recorder index must be positive")
            rec.type_tag = RecorderTypeTag.ElementBasicForce
            rec.material_response = args.word(i + 2)
            rec.material_stress = True
            dofs = []
        elif all_zero_length_nd and response.startswith("zeroLengthND "):
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = response
        elif len(selected) > 0 and all_zero_length_nd and response == "material":
            if n - i in [2, 3]:
                var quantity = zero_length_nd_material_response(args.token(i + 1))
                if quantity != "":
                    rec.type_tag = RecorderTypeTag.ContinuumResponse
                    rec.continuum_response = "zeroLengthND material " + quantity
                    filter_zero_length_nd_springs = quantity not in [
                        "stress",
                        "strain",
                        "tangent",
                        "TempAndElong",
                    ]
                    if n - i == 3:
                        rec.integration_point = args.integer(i + 2)
                    dofs = []
        elif len(selected) > 0 and all_fiber_overlay and response == "axialForce":
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = "axialForce"
            dofs = []
        elif (
            len(selected) > 0
            and (all_section_links or all_multiple_springs)
            and response
            not in [
                "force",
                "forces",
                "globalForce",
                "globalForces",
            ]
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            if response == "section":
                expect(all_section_links, "section response requires twoNodeLinkSection")
                expect(n - i == 2, "twoNodeLinkSection section response takes no integration point")
                rec.local_element_response = args.word(i + 1)
            else:
                rec.local_element_response = response
        elif len(selected) > 0 and all_matrix_links:
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            dofs = []
            if response in ["force", "forces", "globalForce", "globalForces"]:
                rec.continuum_response = "globalForce"
            elif response in ["basicForce", "basicForces"]:
                rec.continuum_response = "basicForce"
            elif response in ["localForce", "localForces"]:
                rec.continuum_response = "localForce"
            elif response in ["localDisplacement", "localDisplacements"]:
                rec.continuum_response = "localDisplacement"
            elif response in [
                "deformation",
                "deformations",
                "basicDeformation",
                "basicDeformations",
                "basicDisplacement",
                "basicDisplacements",
            ]:
                rec.continuum_response = "basicDeformation"
            elif response in ["velocity", "velocities", "basicVelocity", "basicVelocities"]:
                rec.continuum_response = "basicVelocity"
            elif response in [
                "acceleration",
                "accelerations",
                "basicAcceleration",
                "basicAccelerations",
            ]:
                rec.continuum_response = "basicAcceleration"
            elif response in ["accelANDforce", "accelerationANDforce", "accelerationsANDforces"]:
                rec.continuum_response = "accelANDforce"
            elif response in ["defoANDforce", "deformationANDforce", "deformationsANDforces"]:
                rec.continuum_response = "defoANDforce"
            else:
                require(response in ["xaxis", "yaxis", "zaxis"], "matrix link recorder response")
                rec.continuum_response = response
        elif (
            len(selected) > 0
            and all_interaction
            and response
            in [
                "localForce",
                "localForces",
                "chordRotation",
                "chordDeformation",
                "basicDeformation",
            ]
        ):
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = (
                "localForce" if response in ["localForce", "localForces"] else "basicDeformation"
            )
            dofs = []
        elif len(selected) > 0 and all_interaction and response in ["section", "-section"]:
            expect(i + 2 < n, "dispBeamColumnInt section response requires point and response")
            var name = args.word(i + 2)
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.integration_point = args.integer(i + 1)
            if name in ["force", "forces"]:
                rec.continuum_response = "sectionForce"
            elif name in ["deformation", "deformations"]:
                rec.continuum_response = "sectionDeformation"
            else:
                if name not in [
                    "forceAndDeformation",
                    "sigmaY",
                    "tau",
                    "alpha",
                    "iter",
                    "eX",
                    "eY",
                    "e1",
                    "e2",
                    "sX",
                    "sY",
                    "s1",
                    "s2",
                ]:
                    return Reply()
                rec.continuum_response = name
            dofs = []
        elif len(selected) > 0 and all_rocking and response == "basicDeformation":
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = "basicDeformation"
            dofs = []
        elif len(selected) > 0 and all_inertia_truss:
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = response
            dofs = []
        elif len(selected) > 0 and all_tpb and response == "material":
            var component = 0
            if n - i == 4 and args.token(i + 1) in ["component", "material"]:
                component = args.integer(i + 2)
                if component < 1 or component > 10:
                    return Reply()
            elif n - i != 2:
                return Reply()
            rec.type_tag = RecorderTypeTag.ElementBasicForce
            rec.integration_point = 1 + component
            rec.material_stress = True
            rec.material_response = args.word(n - 1)
        elif len(selected) > 0 and all_n4_biaxial and response in ["material", "-material"]:
            rec.type_tag = RecorderTypeTag.ElementBasicForce
            rec.material_stress = True
            rec.integration_point = 1
            rec.material_response = n4_material_response_name(args.word(n - 1))
        elif (
            len(kinds) > 0
            and kinds[0] == "zeroLength"
            and zero_length_rayleigh_response_name(response)
        ) or (all_vertical_gate and response == "zeroLength rayleigh"):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = "zeroLength rayleigh"
        elif all_two_node_links and response.startswith("zeroLength metadata "):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif len(kinds) > 0 and kinds[0] == "zeroLength" and zero_length_metadata(response):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = "zeroLength metadata " + response
        elif len(kinds) > 0 and kinds[0] == "truss" and response == "energy":
            rec.type_tag = RecorderTypeTag.ElementBasicForce
            rec.integration_point = 1
            rec.material_response = "truss energy"
        elif (
            len(kinds) > 0
            and all_uniaxial_material
            and response in ["material", "-material"]
            and n - i in [2, 3]
            and truss_material_output(args.word(n - 1)) != ""
        ):
            for kind in kinds:
                if kind == "zeroLength":
                    if n - i != 3 or response != "material":
                        return Reply()
                elif kind not in ["truss", "corotTruss"]:
                    return Reply()
            rec.integration_point = args.integer(i + 1) if n - i == 3 else 1
            rec.type_tag = RecorderTypeTag.ElementBasicForce
            rec.material_stress = True
            rec.material_response = "truss material " + truss_material_output(args.word(n - 1))
        elif len(selected) > 0 and all_n4_biaxial and response == "axialForce":
            rec.type_tag = RecorderTypeTag.ElementBasicForce
        elif len(selected) > 0 and all_n4_biaxial and response == "basicDeformation":
            rec.type_tag = RecorderTypeTag.ElementDeformation
        elif (
            response in ["material", "-material"]
            and n - i in [2, 3]
            and (
                canonical_uniaxial_response(args.word(n - 1))
                in [
                    "demand",
                    "ratchetCount",
                    "damage",
                    "failure",
                    "vgm",
                    "mvc",
                    "stiffness",
                    "unloading",
                    "plastic",
                ]
                or (
                    hysteretic_sm_response_name(args.word(n - 1))
                    and args.word(n - 1) != "defoDCRMax"
                )
                or "beta" in args.word(n - 1)
                or args.word(n - 1).lower()
                in [
                    "te",
                    "ts",
                    "tq",
                    "ce",
                    "cs",
                    "cq",
                    "equivalenttotalstrain",
                    "equivalentplasticstrain",
                    "cw",
                    "crackwidth",
                    "implexerror",
                    "time",
                ]
            )
            and all_uniaxial_material
        ):
            for kind in kinds:
                require(
                    kind
                    in ["truss", "corotTruss"] if n - i
                    == 2 else kind
                    in ["truss", "corotTruss", "zeroLength", "twoNodeLink"],
                    "uniaxial state recorder element type",
                )
            rec.integration_point = args.integer(i + 1) if n - i == 3 else 1
            expect(
                rec.integration_point > 0, "uniaxial state recorder material index must be positive"
            )
            rec.type_tag = RecorderTypeTag.ElementBasicForce
            var quantity = args.word(n - 1)
            rec.material_response = canonical_uniaxial_response(quantity)
        elif all_triple_x and len(selected) > 0 and sliding_response_name(response) != "":
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = sliding_response_name(response)
        elif all_fp_ptv and len(selected) > 0 and fp_ptv_response_name(response) != "":
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = fp_ptv_response_name(response)
        elif all_tfp and len(selected) > 0 and response in ["v", "V", "vp", "Vp"]:
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response.lower()
        elif all_inno3d and len(selected) > 0:
            rec.continuum_response = inno3d_response_name(response)
            require(rec.continuum_response != "", "Inno3DPnPJoint recorder response " + response)
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            if rec.continuum_response == "spring":
                require(n - i == 3, "Inno3DPnPJoint spring recorder response form")
                rec.integration_point = args.integer(i + 1) - 1
                require(0 <= rec.integration_point < 32, "Inno3DPnPJoint spring index")
                rec.continuum_material_response = args.word(i + 2)
        elif all_remote_response and len(selected) > 0:
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = "remote " + remote_response
        elif all_rocking_bc and len(selected) > 0:
            if response in ["force", "forces", "globalForce", "globalForces"]:
                rec.continuum_response = "force"
            elif response in ["basicForce", "basicForces"]:
                rec.continuum_response = "basicForce"
            elif response in ["localForce", "localForces"]:
                rec.continuum_response = "localForce"
            elif response in ["sL", "slip"]:
                rec.continuum_response = "sL"
            elif response in [
                "localDisplacements",
                "forceratioN",
                "forceratioT",
                "forceratioNmax",
                "forceratioTmax",
                "Dtmax",
            ]:
                rec.continuum_response = response
            else:
                require(len(selected) == 1, "RockingBC distribution recorder requires one element")
                var time_record = rec
                time_record.type_tag = RecorderTypeTag.ContinuumResponse
                time_record.continuum_response = "rockingDistributionResult"
                add_element_recorder(s, time_record, selected[0], [], None)
                rec.type_tag = RecorderTypeTag.ContinuumResponse
                for field in ["Yup", "Up", "Ys", "S"]:
                    rec.output = response + "_" + field + ".txt"
                    rec.continuum_response = "rockingDistribution " + field
                    add_element_recorder(s, rec, selected[0], [], None)
                return Reply()
            rec.type_tag = RecorderTypeTag.ContinuumResponse
        elif all_beam_gt and len(selected) > 0:
            if response == "material" and n - i >= 3:
                rec.continuum_response = "material " + args.word(i + 2)
            else:
                rec.continuum_response = beam_gt_response_name(response)
            if rec.continuum_response == "":
                return Reply()
            rec.type_tag = RecorderTypeTag.ContinuumResponse
        elif all_wheel_rail and len(selected) > 0:
            if response in ["activeData", "activeDatas"]:
                rec.continuum_response = "activeData"
            elif response in ["contactData", "contactDatas"]:
                rec.continuum_response = "contactData"
            elif response in ["localForce", "localForces"]:
                rec.continuum_response = "localForce"
            else:
                return Reply()
            rec.type_tag = RecorderTypeTag.ContinuumResponse
        elif (
            not (all_masonry and len(selected) > 0)
            and not (
                (all_axial or all_two_node_links or all_coupled_zero_lengths)
                and response in ["material", "-material"]
            )
            and continuum_response(rec, kinds, all_cap_plasticity, args, i, n, text_point_selector)
        ):
            filter_material_points = text_point_selector
            dofs = []
        elif len(selected) > 0 and all_joint3d:
            rec.continuum_response = joint3d_response_name(response)
            require(rec.continuum_response != "", "Joint3D recorder response " + response)
            rec.type_tag = RecorderTypeTag.ContinuumResponse
        elif len(selected) > 0 and all_joint2d and joint2d_response(rec, args, i, n):
            dofs = []
        elif len(selected) > 0 and all_beam_column_joint and joint_response(rec, args, i, n):
            dofs = []
        elif (
            len(selected) > 0
            and all_mvlem_3d
            and response.lower()
            in [
                "curvature",
                "fiber_strain",
                "fiber_stress_concrete",
                "fiber_stress_steel",
                "shear_force_deformation",
                "sheardef",
            ]
        ):
            rec.type_tag = RecorderTypeTag.SfiWallResponse
            rec.wall_response = response.lower()
            dofs = []
        elif all_sfi and response.lower() in ["rcpanel", "rc_panel", "sheardef", "curvature"]:
            rec.type_tag = RecorderTypeTag.SfiWallResponse
            rec.wall_response = response.lower()
            if rec.wall_response in ["rcpanel", "rc_panel"]:
                expect(n - i == 3, "RCPanel recorder expects panel and response")
                var panel = args.integer_token(i + 1)
                expect(panel >= 1, "RCPanel recorder expects positive panel")
                rec.integration_point = panel - 1
                rec.wall_response = args.word(i + 2).lower()
            dofs = []
        elif len(selected) > 0 and all_beam_contact_3d:
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif (
            len(selected) > 0
            and all_simple_contact
            and contact
            in [
                "force",
                "frictionforce",
                "forcescalar",
            ]
        ):
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = contact
            dofs = []
        elif all_kikuchi and len(selected) > 0:
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = response
        elif (
            all_end_contact
            and len(selected) > 0
            and contact in ["force", "primaryforce", "masterforce"]
        ):
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = contact
            dofs = []
        elif all_penalty_beam_contact and len(selected) > 0 and response == "gap":
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif all_contact and contact in [
            "force",
            "frictionforce",
            "forcescalar",
            "masterforce",
            "primaryforce",
        ]:
            if contact == "force":
                rec.type_tag = RecorderTypeTag.ContactSecondaryForce
            elif contact == "frictionforce":
                rec.type_tag = RecorderTypeTag.ContactFrictionForce
            elif contact == "forcescalar":
                rec.type_tag = RecorderTypeTag.ContactScalarForce
            else:
                rec.type_tag = RecorderTypeTag.ContactPrimaryForce
        elif len(selected) > 0 and all_pile_toe and response in ["reaction", "reactions"]:
            rec.type_tag = RecorderTypeTag.ElementForce
        elif (
            len(selected) > 0
            and all_surface_contact
            and response in ["pressure", "gap", "stiff", "stiffness", "localForce", "localForces"]
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif all_masonry and len(selected) > 0:
            var mason = masonry_response(response, any_masonry_3d)
            if mason != "":
                rec.type_tag = RecorderTypeTag.ElementLocalForce
                rec.local_element_response = mason
            elif (
                response in ["force", "forces", "globalForces", "globalforces"]
                and not any_masonry_3d
            ):
                rec.type_tag = RecorderTypeTag.ElementForce
            elif response == "material" and any_masonry_3d and n - i == 3:
                rec.type_tag = RecorderTypeTag.ElementLocalForce
                rec.local_element_response = "material " + args.word(i + 1) + " " + args.word(i + 2)
            else:
                return Reply()
        elif (
            all_lehigh
            and len(selected) > 0
            and response
            in ["localForces", "localForce", "elementForces", "basicForces", "defo", "Deformation"]
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif (
            all_axial_equilibrium
            and len(selected) > 0
            and response in ["basicForce", "basicForces"]
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = "basicForce"
        elif (
            all_vertical_gate
            and len(selected) > 0
            and response
            in [
                "basicStiffness",
                "defoANDforce",
                "deformationANDforces",
                "deformationsANDforces",
            ]
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = (
                "basicStiffness" if response == "basicStiffness" else "defoANDforce"
            )
        elif all_gnl and len(selected) > 0:
            return Reply()
        elif (
            all_component
            and len(selected) > 0
            and response in ["hingeDefoAndForce", "hingeTangent", "basicStiffness"]
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif (
            len(selected) > 0
            and all_inelastic_ys
            and response
            in [
                "force",
                "forces",
                "globalForce",
                "globalForces",
                "localForce",
            ]
        ):
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            if response == "localForce":
                rec.continuum_response = "recorderTime" if echo_time else "empty"
            else:
                rec.continuum_response = response
        elif response in ["force", "forces", "forceG", "forcesG", "globalForce", "globalForces"]:
            rec.type_tag = RecorderTypeTag.ElementForce
        elif any_multi_fp:
            require(False, "MultiFP2d recorder response " + response)
        elif (
            len(selected) > 0
            and all_asd_contact
            and asd_zero_length_contact_response(response) != ""
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = asd_zero_length_contact_response(response)
        elif (
            len(selected) > 0
            and (all_yamamoto_hdr or all_bw_mod or all_fp_ptv)
            and response in ["localDisplacement", "localDisplacements"]
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = "localDisplacement"
        elif (
            all_bw_mod
            and len(selected) > 0
            and response
            in ["hystereticParameter", "hystParameter", "hystereticParam", "hystParam", "z"]
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = "z"
        elif (
            len(selected) > 0
            and all_planar_integrated
            and response
            in [
                "basicForce",
                "basicForces",
                "basicStiffness",
                "plasticRotation",
                "plasticDeformation",
                "integrationPoints",
                "integrationWeights",
            ]
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif (
            len(selected) > 0
            and all_gradient
            and response
            in [
                "section",
                "force",
                "forces",
                "globalForce",
                "globalForces",
                "localForce",
                "localForces",
                "basicForce",
                "basicForces",
                "localStrain",
                "localStrains",
                "nonlocalStrain",
                "nonlocalStrains",
                "Hdiagonal",
            ]
        ):
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = response
            if response == "section":
                expect(i + 3 == n, "gradient beam section recorder expects index and response")
                rec.integration_point = args.integer(i + 1)
                var quantity = args.word(i + 2)
                require(
                    quantity in ["force", "forces", "deformation", "deformations"],
                    "gradient beam section response",
                )
                rec.continuum_response = (
                    "section force" if quantity in ["force", "forces"] else "section deformation"
                )
        elif (
            len(selected) > 0
            and all_elastic_warping
            and response
            in [
                "section",
                "basicForce",
                "basicForces",
                "basicDeformation",
                "chordDeformation",
                "chordRotation",
            ]
        ):
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            if response == "section":
                expect(i + 3 == n, "warping section recorder expects index and response")
                rec.integration_point = args.integer(i + 1)
                var quantity = args.word(i + 2)
                require(
                    quantity in ["force", "forces", "deformation", "deformations"],
                    "warping section response",
                )
                rec.continuum_response = (
                    "section force" if quantity in ["force", "forces"] else "section deformation"
                )
            else:
                rec.continuum_response = (
                    "basicForce" if response
                    in ["basicForce", "basicForces"] else "basicDeformation"
                )
        elif response == "beamDynamic total":
            rec.type_tag = RecorderTypeTag.ElementForce
            rec.local_element_response = response
        elif response.startswith("beamDynamic "):
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = response
        elif response == "beamSpatialDeformation":
            rec.type_tag = RecorderTypeTag.ElementDeformation
            rec.local_element_response = response
        elif response.startswith("beamLocal "):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif response.startswith("beamGeometry "):
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = response
        elif response in ["localForce", "localForces"]:
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = "loadedLocalForce"
        elif response in ["basicForce", "basicForces"]:
            rec.type_tag = RecorderTypeTag.ElementBasicForce
        elif all_axial and response == "axialForce":
            rec.type_tag = RecorderTypeTag.ElementBasicForce
        elif all_axial and response in ["material", "-material"] and i + 1 < n:
            var first = i + 1
            if n > first + 1 and args.token(first) == "1":
                first += 1
            var name = args.token(first)
            if name not in [
                "stress",
                "tangent",
                "strain",
                "plasticStrain",
                "stressStrain",
                "stressANDstrain",
                "stressAndStrain",
                "stressStrainTangent",
                "stressANDstrainANDtangent",
                "CreepStressStrainTangent",
            ]:
                return Reply()
            rec.type_tag = RecorderTypeTag.ElementBasicForce
            rec.material_response = name
            rec.material_stress = True
        elif response in [
            "deformation",
            "deformations",
            "deformatons",
            "basicDeformation",
            "basicDeformations",
            "basicDisplacement",
            "basicDisplacements",
            "chordRotation",
            "chordDeformation",
        ]:
            rec.type_tag = RecorderTypeTag.ElementDeformation
        elif response == "plasticRotation" or (
            all_mvlem
            and response.lower()
            in [
                "curvature",
                "fiber_strain",
                "fiber_stress_concrete",
                "fiber_stress_steel",
                "shear_force_deformation",
            ]
        ):
            return Reply()
        elif response == "section" and n - i == 2 and has_beam_fiber_section(s, selected):
            var quantity = composite_fiber_section_quantity(args.word(i + 1))
            if not quantity:
                return empty_element_recorder(s, rec^, selected[0], echo_time, python)
            section = 0
            rec.type_tag = RecorderTypeTag.SectionFiberStressStrain
            rec.continuum_response = "section " + quantity
            dofs = []
        elif response == "section" or (
            response == "sectionX" and has_beam_fiber_section(s, selected)
        ):
            expect(i + 2 < n, "section recorder expects index and response")
            var by_location = response == "sectionX"
            var all_points = not by_location and args.token(i + 1) in ["fiber", "fiberIndex"]
            var start = i + 1 if all_points else i + 2
            section = 0 if all_points else 1 if by_location else element_response_index(args, i + 1)
            var kind = args.word(start)
            var fiber_beam = has_beam_fiber_section(s, selected)
            if fiber_beam and not (all_points or by_location) and section.value() <= 0:
                return empty_element_recorder(s, rec^, selected[0], echo_time, python)
            if kind in ["fiber", "fiberIndex"]:
                if (
                    n - start not in [3, 4, 5]
                    or not fiber_beam
                    or (kind == "fiberIndex" and (n - start != 3 or s.dimension == 3))
                ):
                    return Reply()
                var name = beam_fiber_material_response(args.word(n - 1))
                if not name:
                    return empty_element_recorder(s, rec^, selected[0], echo_time, python)
                rec.type_tag = RecorderTypeTag.SectionFiberStressStrain
                if n - start == 3:
                    rec.continuum_response = String(
                        "index ", element_response_index(args, start + 1), " ", name
                    )
                else:
                    rec.continuum_response = name^
                    rec.fiber_y = element_response_coordinate(args, start + 1)
                    if s.dimension == 3:
                        rec.fiber_z = element_response_coordinate(args, start + 2)
                    if n - start == 5:
                        rec.fiber_material = element_response_index(args, start + 3)
                        var exists = False
                        for material in s.input.materials:
                            exists = exists or material.id == rec.fiber_material
                        if not exists:
                            return empty_element_recorder(s, rec^, selected[0], echo_time, python)
            elif fiber_beam and fiber_section_quantity(kind):
                rec.type_tag = RecorderTypeTag.SectionFiberStressStrain
                rec.continuum_response = "section " + fiber_section_quantity(kind)
            elif kind in ["force", "forces"]:
                rec.type_tag = RecorderTypeTag.SectionForce
            elif kind in ["deformation", "deformations"]:
                rec.type_tag = RecorderTypeTag.SectionDeformation
            if fiber_beam and rec.type_tag == RecorderTypeTag.Unknown:
                return empty_element_recorder(s, rec^, selected[0], echo_time, python)
            require(
                rec.type_tag != RecorderTypeTag.Unknown, "Element section recorder response " + kind
            )
            if by_location:
                if rec.type_tag == RecorderTypeTag.SectionForce:
                    rec.continuum_response = "section force"
                elif rec.type_tag == RecorderTypeTag.SectionDeformation:
                    rec.continuum_response = "section deformation"
                rec.type_tag = RecorderTypeTag.SectionFiberStressStrain
                rec.continuum_response = String(
                    "sectionX ",
                    element_response_coordinate(args, i + 1),
                    " ",
                    rec.continuum_response,
                )
            elif rec.type_tag != RecorderTypeTag.SectionFiberStressStrain:
                rec.delta_t = 0.0
            dofs = []
    if (
        family == "Element"
        and (all_two_node_links or all_coupled_zero_lengths or all_zero_length_nd)
        and len(selected) > 0
        and rec.type_tag == RecorderTypeTag.Unknown
        and response in ["material", "-material"]
    ):
        if echo_time:
            if python:
                rec.type_tag = RecorderTypeTag.SessionTime
                s.input.recorders.append(rec^)
            else:
                rec.type_tag = RecorderTypeTag.ContinuumResponse
                rec.continuum_response = "recorderTime"
                add_element_recorder(s, rec, selected[0], [], None)
        return Reply()
    require(rec.type_tag != RecorderTypeTag.Unknown, family + " recorder response " + response)
    if explicit_elements and len(selected) == 0 and family == "Element" and not python:
        return empty_tcl_element_recorder(s, rec^)
    # ElasticBeam2d::setResponse registers the typo "deformatons" alongside
    # basicDeformation(s). Unsupported requests contribute no data columns.
    var missing_response = False
    var recorded = 0
    for j in range(len(selected)):
        if family == "Element" and rec.type_tag == RecorderTypeTag.ElementDeformation:
            var elastic_2d = kinds[j] == "elasticBeamColumn2d"
            if (
                elastic_2d
                and response
                in ["deformation", "deformations", "basicDisplacement", "basicDisplacements"]
            ) or (not elastic_2d and response == "deformatons"):
                missing_response = True
                continue
        if (
            not python
            and response == "section"
            and kinds[j] in ["elasticBeamColumn2d", "elasticBeamColumn3d"]
        ):
            # ElasticBeam2d/3d::setResponse do not supply a section response.
            continue
        if filter_material_points and not 0 <= rec.integration_point < solid_points(kinds[j]):
            # setResponse has no response object for this element.
            continue
        if (
            filter_link_material_points
            and not 1 <= rec.integration_point <= link_material_counts[j]
        ):
            continue
        if filter_zero_length_nd_springs and not zero_length_nd_has_spring[j]:
            continue
        var id = selected[j]
        if rec.shell_fiber > 0 and kinds[j] == "ASDShellQ4" and not _has_asd_quad_fiber(s, id, rec):
            missing_response = True
            continue
        add_element_recorder(s, rec, id, dofs, section)
        recorded += 1
    if recorded == 0 and missing_response:
        return empty_element_recorder(s, rec^, selected[0], echo_time, python)
    if recorded == 0 and not python and family == "Element" and response == "section":
        rec.delta_t = delta
        return empty_tcl_element_recorder(s, rec^)
    if (
        (filter_material_points or filter_link_material_points or filter_zero_length_nd_springs)
        and recorded == 0
        and echo_time
    ):
        if python:
            rec.type_tag = RecorderTypeTag.SessionTime
            s.input.recorders.append(rec^)
        else:
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = "recorderTime"
            add_element_recorder(s, rec, selected[0], [], None)
    return Reply()
