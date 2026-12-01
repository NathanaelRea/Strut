from ..reply import Reply
from .joint2d import joint2d_response
from engine_api.builder.joint2d import has_joint_center
from engine_api.builder.recorders import sample_displacement_recorders
from tag_types import RecorderTypeTag
from solver.run_case.input_types import RecorderInput
from engine_api.case_builder import CaseBuilder
from engine_api.builder.recorders import (
    add_node_recorder,
    add_element_recorder,
    add_drift_recorder,
    has_force_beam_fiber_section,
)
from ..args import CommandArgs, expect, require


def collect_ids[A: CommandArgs](args: A, var i: Int, n: Int) -> List[Int]:
    var ids: List[Int] = []
    while i < n:
        try:
            ids.append(args.integer_token(i))
        except:
            break
        i += 1
    return ids^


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


def solid_points(kind: String) -> Int:
    if kind == "tri6n":
        return 3
    if kind in ["SSPbrick", "SSPbrickUP", "SSPquad", "SSPquadUP", "FourNodeTetrahedron"]:
        return 1
    if kind in ["stdBrick", "bbarBrick", "brickUP", "bbarBrickUP"]:
        return 8
    if kind in ["quad8n", "quad9n", "9_4_QuadUP"]:
        return 9
    if kind == "20_8_BrickUP":
        return 27
    if kind in [
        "enhancedQuad",
        "bbarQuad",
        "quad3d",
        "fourNodeQuad",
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
](mut rec: RecorderInput, kinds: List[String], args: A, i: Int, n: Int) raises -> Bool:
    var kind = args.word(i)
    var response = kind
    var point = 1
    var shell = len(kinds) > 0
    var ssp = True
    var ssp_quad_up = len(kinds) > 0
    for element_kind in kinds:
        shell = shell and element_kind in [
            "shell",
            "ShellMITC9",
            "ShellDKGT",
            "ShellDKGQ",
            "ShellNLDKGT",
            "ShellNLDKGQ",
            "ASDShellT3",
            "ASDShellQ4",
        ]
        ssp = ssp and element_kind in ["SSPbrick", "SSPbrickUP", "SSPquad", "SSPquadUP"]
        ssp_quad_up = ssp_quad_up and element_kind == "SSPquadUP"
    if shell and kind in ["stresses", "strains"]:
        require("ShellMITC9" not in kinds, "ShellMITC9 recorder requires an integration point")
        point = 0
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
        point = args.integer_token(i + 1)
        response = args.word(i + 2)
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
    var delta = 0.0
    var series = -1
    var perp: Optional[Int] = None
    var nodes: List[Int] = []
    var elements: List[Int] = []
    var dofs: List[Int] = []
    var i_nodes: List[Int] = []
    var j_nodes: List[Int] = []
    var i = 2
    while i < n:
        var flag = args.word(i)
        if not flag.startswith("-"):
            break
        i += 1
        if flag in ["-time", "-load", "-closeOnWrite", "-wipe"]:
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
            i += len(elements)
        elif flag == "-region":
            require(i < n, "recorder -region requires a tag")
            var tag = args.integer(i)
            require(tag in s.analysis_state.regions, "unknown recorder region " + String(tag))
            nodes = s.analysis_state.regions[tag][0].copy()
            elements = s.analysis_state.regions[tag][1].copy()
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
            elif flag == "-precision":
                _ = args.integer_token(i)
            elif flag == "-dT":
                delta = args.number(i)
            elif flag == "-timeSeries":
                series = args.integer_token(i)
            else:
                perp = args.integer_token(i)
            i += 1

    expect(path != "", "recorder requires -file")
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
            elif response == "reaction":
                rec.type_tag = RecorderTypeTag.NodeReaction
        else:
            expect(
                len(nodes) > 0 and len(dofs) > 0, "EnvelopeNode recorder requires -node and -dof"
            )
            if response == "disp":
                rec.type_tag = RecorderTypeTag.EnvelopeNodeDisplacement
            elif response == "accel":
                rec.type_tag = RecorderTypeTag.EnvelopeNodeAcceleration
        require(rec.type_tag != RecorderTypeTag.Unknown, family + " recorder response " + response)
        if response == "accel":
            rec.time_series_tag = series
        for node in nodes:
            var joint_center = has_joint_center(s, node)
            if joint_center:
                for dof in dofs:
                    require(dof <= 3, "Joint2D center recorder DOF above three")
            if family == "EnvelopeNode" or node in s.nodes or joint_center:
                add_node_recorder(s, rec, node, dofs)
        return Reply()

    require(family in ["Element", "EnvelopeElement"], "recorder type " + family)
    var selected: List[Int] = []
    var kinds: List[String] = []
    var all_surface_contact = True
    var all_pile_toe = True
    var all_absorbing = True
    var all_contact = True
    var all_asd_contact = True
    var all_beam_column_joint = True
    var all_joint2d = True
    var all_zero_length = True
    var all_zero_length_nd = True
    var all_mvlem = True
    var all_mvlem_3d = True
    var all_sfi = True
    var any_multi_fp = False
    var all_truss = True
    var all_axial = True
    for id in elements:
        for element in s.input.elements:
            if element.id == id:
                selected.append(id)
                kinds.append(element.type)
                all_contact = all_contact and element.type == "BeamContact2D"
                all_surface_contact = all_surface_contact and element.type in [
                    "zeroLengthContactNTS2D",
                    "zeroLengthInterface2D",
                ]
                all_pile_toe = all_pile_toe and element.type == "PileToe3D"
                all_asd_contact = all_asd_contact and element.type == "zeroLengthContactASDimplex"
                all_beam_column_joint = all_beam_column_joint and element.type == "beamColumnJoint"
                all_joint2d = all_joint2d and element.type == "Joint2D"
                all_zero_length = all_zero_length and element.type == "zeroLength"
                all_zero_length_nd = all_zero_length_nd and element.type == "zeroLengthND"
                all_mvlem = all_mvlem and element.type == "MVLEM"
                all_mvlem_3d = all_mvlem_3d and element.type == "MVLEM_3D"
                all_sfi = all_sfi and element.type in ["SFI_MVLEM", "SFI_MVLEM_3D"]
                all_absorbing = all_absorbing and element.type in [
                    "ASDAbsorbingBoundary2D",
                    "ASDAbsorbingBoundary3D",
                ]
                any_multi_fp = any_multi_fp or element.type == "MultiFP2d"
                all_truss = all_truss and element.type == "truss"
                all_axial = all_axial and element.type in ["truss", "corotTruss"]
                break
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
        if len(selected) > 0 and all_absorbing and asd_response in ["stage", "G", "v", "rho", "E"]:
            rec.type_tag = RecorderTypeTag.ASDResponse
            rec.asd_response = asd_response^
            dofs = []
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
        elif len(selected) > 0 and all_zero_length_nd and response == "material":
            require(n - i in [2, 3], "zeroLengthND material recorder response form")
            rec.type_tag = RecorderTypeTag.ContinuumResponse
            rec.continuum_response = "material"
            rec.continuum_material_response = args.word(i + 1)
            if rec.continuum_material_response == "Tangent":
                rec.continuum_material_response = "tangent"
            if n - i == 3:
                rec.stress_components = args.integer(i + 2)
            dofs = []
        elif continuum_response(rec, kinds, args, i, n):
            dofs = []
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
        elif response in ["force", "forces", "forceG", "forcesG", "globalForce", "globalForces"]:
            rec.type_tag = RecorderTypeTag.ElementForce
        elif any_multi_fp:
            require(False, "MultiFP2d recorder response " + response)
        elif (
            len(selected) > 0
            and all_asd_contact
            and response
            in [
                "localForce",
                "localForces",
                "localForceImplex",
                "localForcesImplex",
                "localDisplacement",
                "localDispJump",
                "displacement",
                "dispJump",
                "slip",
                "slipMultiplier",
                "normalContactForce",
                "NormalContactForce",
                "tangentialContactForce",
                "TangentialContactForce",
                "cres",
            ]
        ):
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            rec.local_element_response = response
        elif response in ["localForce", "localForces"]:
            rec.type_tag = RecorderTypeTag.ElementLocalForce
            if python:
                rec.local_element_response = "loadedLocalForce"
        elif response in ["basicForce", "basicForces"]:
            if all_truss:
                return Reply()
            rec.type_tag = RecorderTypeTag.ElementBasicForce
        elif all_axial and (
            response == "axialForce"
            or (response == "material" and i + 2 == n and args.word(i + 1) == "stress")
        ):
            rec.type_tag = RecorderTypeTag.ElementBasicForce
            rec.material_stress = response == "material"
        elif response in [
            "deformation",
            "deformations",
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
        elif response == "section":
            expect(i + 2 < n, "section recorder expects index and response")
            section = args.integer_token(i + 1)
            var kind = args.word(i + 2)
            if kind == "fiber":
                if (
                    n - i != 7
                    or args.word(i + 6) != "stressStrain"
                    or not has_force_beam_fiber_section(s, selected)
                ):
                    return Reply()
                rec.type_tag = RecorderTypeTag.SectionFiberStressStrain
                rec.fiber_y = args.number(i + 3)
                rec.fiber_z = args.number(i + 4) if s.dimension == 3 else 0.0
                rec.fiber_material = args.integer(i + 5)
                require(rec.fiber_material >= 0, "section fiber stressStrain material tag")
            elif kind in ["force", "forces"]:
                rec.type_tag = RecorderTypeTag.SectionForce
            elif kind in ["deformation", "deformations"]:
                rec.type_tag = RecorderTypeTag.SectionDeformation
            require(
                rec.type_tag != RecorderTypeTag.Unknown, "Element section recorder response " + kind
            )
            if rec.type_tag != RecorderTypeTag.SectionFiberStressStrain:
                rec.delta_t = 0.0
            dofs = []
    require(rec.type_tag != RecorderTypeTag.Unknown, family + " recorder response " + response)
    for id in selected:
        var solver_section = section
        if section and id in s.elements_state.uniform_elastic_hinges_3d:
            var point = section.value()
            require(point in [1, 6], "3D beamWithHinges interior section recorder")
            solver_section = 1 if point == 1 else 3
        add_element_recorder(s, rec, id, dofs, solver_section)
    return Reply()
