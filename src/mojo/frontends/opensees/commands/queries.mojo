from .element_responses import (
    planar_beam_response,
    beam_geometry_response,
    beam_dynamic_response,
    beam_local_response,
    spatial_beam_deformation_response,
    beam_fiber_material_response,
    fiber_section_quantity,
    composite_fiber_section_quantity,
    corot_truss_response,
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
from engine_api.case_builder import CaseBuilder
from engine_api.builder.modal_planar import initial_modulus
from sections.nd_fiber import SectionMatrix, SectionVector
from solver.run_case.input_types import SectionInput
from std.math import sqrt
from solver.run_case.recorder.beam_matrices import (
    beam_section_index,
    integrate_beam_tangents,
    uniform_elastic_beam_matrix,
    elastic_section_tangent,
    section_matrix_values,
)
from elements.beam_gt import beam_gt_response_name
from materials.uniaxial.hysteretic_sm import hysteretic_sm_response_name
from elements.actuator_channel import remote_element_type, remote_response_name
from .joint2d import inno3d_response_name
from .joint2d import joint3d_response_name
from elements.fp_ptv_state import fp_ptv_response_name
from elements.triple_pendulum_thermal import sliding_response_name
from std.math import abs
from elements.masonry_panel import masonry_response
from .recorders import canonical_uniaxial_response, quad_field_response
from ..reply import Reply, numeric_reply
from engine_api.session import CaseSession
from ..args import (
    CommandArgs,
    element_response_coordinate,
    element_response_index,
    expect,
    optional_integer,
    require,
)
from ..value_args import CommandValue, ValueArgs


def node_response[
    A: CommandArgs
](
    mut session: CaseSession,
    command: String,
    n: Int,
    args: A,
    dofs: Int,
    opened: Bool,
) raises -> Reply:
    expect(2 <= n <= 3, "node query requires an existing node and optional DOF")
    var tag = args.integer(1)
    var dof = optional_integer(args, n, 2, 0)
    expect(dof <= dofs, "node " + String(tag) + " has " + String(dofs) + " DOFs")
    var start = 0
    var values: List[Float64] = []
    if opened:
        var response = session.node_state(tag)
        var field = 0
        if command == "nodeVel":
            field = 1
        elif command == "nodeAccel":
            field = 2
        start = field * response.node_dofs
        swap(values, response.values)
    else:
        values.resize(dofs, 0.0)
    if dof > 0:
        return numeric_reply(values, start + dof - 1, 1, True)
    return numeric_reply(values, start, dofs, False)


def element_response[
    A: CommandArgs
](
    mut session: CaseSession,
    command: String,
    n: Int,
    args: A,
    model_dimension: Int,
    element_type: String,
    live: Bool,
) raises -> Reply:
    expect(n >= 2, command + " expects an element")
    var tag = args.integer(1)
    var kind = String("forces")
    var section = 1
    var dof = 0
    var material_stress = False
    if command == "eleForce":
        expect(n <= 3, "eleForce expects an element and optional DOF")
        dof = optional_integer(args, n, 2, 0)
    else:
        expect(n >= 3, "eleResponse expects an element and response")
        kind = args.word(2)
    var section_x = (
        live
        and kind == "sectionX"
        and element_type
        in ["forceBeamColumn2d", "dispBeamColumn2d", "forceBeamColumn3d", "dispBeamColumn3d"]
    )
    if section_x:
        if n < 5:
            return Reply(List[Float64]())
        var point = session.element_response(
            tag, String("fiber_section_location ", element_response_coordinate(args, 3))
        )
        if len(point) != 1 or point[0] <= 0.0:
            return Reply(List[Float64]())
        section = Int(point[0])
        kind = "section"
    if command == "eleResponse" and element_type == "InertiaTruss":
        if n == 3:
            # Domain::getElementResponse handles this spelling before setResponse.
            if kind == "forces":
                return Reply(session.element_response(tag, "element_force"))
            var response = inertia_truss_response(kind)
            if response != "":
                return Reply(session.element_response(tag, "inertia truss " + response))
        return Reply(List[Float64]())
    if command == "eleResponse" and element_type in ["truss2", "corotTruss2"]:
        if n == 3:
            var response = auxiliary_truss_response(kind, element_type == "corotTruss2")
            if response == "force":
                return Reply(session.element_response(tag, "element_force"))
            if response == "axialForce":
                return Reply(session.element_response(tag, "element_basic_force"))
            if response == "basicDeformation":
                return Reply(session.element_response(tag, "element_deformation"))
        elif kind in ["material", "-material"] and (n == 4 or (n == 5 and args.token(3) == "1")):
            var response = link_material_response(args.word(n - 1))
            if response != "":
                return Reply(session.element_response(tag, "link material " + response))
        return Reply(List[Float64]())
    if command == "eleResponse" and element_type in ["trussSection", "corotTrussSection"]:
        var response = String("")
        if kind == "section" and (n == 4 or (n == 5 and args.token(3) == "1")):
            response = section_truss_nested_response(args.word(n - 1))
        elif n == 3:
            response = section_truss_response(kind, element_type == "corotTrussSection")
        if response == "":
            return Reply(List[Float64]())
        if response == "force":
            response = "element_force"
        elif response == "localForce":
            response = "element_local_force"
        elif response == "axialForce":
            response = "element_basic_force"
        elif response == "basicDeformation":
            response = "element_deformation"
        return Reply(session.element_response(tag, response))
    if command == "eleResponse" and element_type == "zeroLengthND":
        if n == 3:
            var response = zero_length_nd_response(kind)
            if response == "force":
                return Reply(session.element_response(tag, "element_force"))
            if response != "":
                return Reply(session.element_response(tag, response))
        elif kind == "material" and n in [4, 5]:
            var response = zero_length_nd_material_response(args.token(3))
            if response != "":
                var component = optional_integer(args, n, 4, 0)
                return Reply(
                    session.element_response(tag, "zeroLengthND material " + response, component)
                )
        return Reply(List[Float64]())
    if command == "eleResponse" and element_type == "CoupledZeroLength":
        if n == 3 and coupled_zero_length_response(kind) == "force":
            return Reply(session.element_response(tag, "element_force"))
        if n == 4 and kind == "material":
            var response = link_material_response(args.word(3))
            if response != "":
                return Reply(session.element_response(tag, "link material " + response))
        return Reply(List[Float64]())
    if command == "eleResponse" and element_type == "twoNodeLink":
        if n == 3:
            var response = two_node_link_response(kind)
            if response == "":
                return Reply(List[Float64]())
            if response == "force":
                response = "element_force"
            elif response == "localForce":
                response = "element_local_force"
            elif response == "basicForce":
                response = "element_basic_force"
            elif response == "basicDeformation":
                response = "element_deformation"
            return Reply(session.element_response(tag, response))
        if kind == "material" and n == 5:
            var response = link_material_response(args.word(4))
            if response != "":
                var index: Int
                try:
                    index = args.integer(3)
                except:
                    return Reply(List[Float64]())
                return Reply(session.element_response(tag, "link material " + response, index))
        elif kind == "-material" or kind == "material":
            return Reply(List[Float64]())
    if command == "eleResponse" and element_type == "zeroLengthSection":
        var response = String("")
        if kind == "section" and (n == 4 or (n == 5 and args.token(3) == "1")):
            response = zero_length_section_nested_response(args.word(n - 1))
        elif n == 3:
            response = zero_length_section_response(kind)
        if response == "":
            return Reply(List[Float64]())
        if response == "force":
            response = "element_force"
        return Reply(session.element_response(tag, response))
    if command == "eleResponse" and element_type == "SSPquadUP":
        if kind in ["stress", "stresses", "stress2D3"]:
            var components = 3 if kind == "stress2D3" else 0
            return Reply(session.element_response(tag, "ssp_quad_up_field", components, True))
        if kind in ["strain", "strains", "strain2D3"]:
            return Reply(session.element_response(tag, "ssp_quad_up_field", 0, False))
    if command == "eleResponse" and element_type in ["truss", "corotTruss", "zeroLength"]:
        if n == 3 and element_type == "truss" and kind == "energy":
            return Reply(session.element_response(tag, "truss energy"))
        if n == 3 and element_type == "zeroLength" and zero_length_metadata(kind):
            return Reply(session.element_response(tag, "zeroLength metadata " + kind))
        if kind == "material" or (kind == "-material" and element_type != "zeroLength"):
            if n in [4, 5]:
                var response = truss_material_output(args.word(n - 1))
                if response != "":
                    if n == 4 and element_type == "zeroLength":
                        return Reply(List[Float64]())
                    var index = 1
                    if n == 5:
                        try:
                            index = args.integer(3)
                        except:
                            return Reply(List[Float64]())
                    return Reply(session.element_response(tag, "truss material " + response, index))
    if command == "eleResponse" and element_type == "zeroLength":
        if zero_length_rayleigh_response_name(kind):
            return Reply(session.element_response(tag, "zeroLength rayleigh"))
        if kind in ["globalDampingForce", "globalDampingForces"]:
            return Reply(session.element_response(tag, "zeroLength global damping"))
        if kind in [
            "basicDampingForce",
            "basicDampingForces",
            "localDampingForce",
            "localDampingForces",
        ]:
            return Reply(session.element_response(tag, "zeroLength basic damping"))
    if command == "eleResponse" and element_type in ["fourNodeQuad", "quad"]:
        var field = quad_field_response(kind)
        if field != "":
            if live:
                return Reply(session.element_response(tag, "quad " + field))
            return Reply(List[Float64](length=12, fill=0.0))
    if command == "eleResponse":
        var dynamic_response = beam_dynamic_response(element_type, kind)
        if dynamic_response:
            return Reply(session.element_response(tag, dynamic_response.value()))
        var geometry_response = beam_geometry_response(
            element_type, kind, args.token(3) if n > 3 else String("")
        )
        if geometry_response:
            return Reply(session.element_response(tag, geometry_response.value()))
        if kind in ["sectionTags", "sectionDisplacements"]:
            return Reply(List[Float64]())
    if command == "eleResponse" and n == 3:
        if element_type == "zeroLength" and kind in [
            "globalForce",
            "basicDeformations",
            "axialForce",
        ]:
            return Reply(List[Float64]())
        if kind == "basicStiffness" and element_type in ["truss", "zeroLength"]:
            return Reply(session.element_response(tag, "frame_basic_stiffness"))
        if element_type == "zeroLength" and kind in [
            "defoANDforce",
            "deformationANDforces",
            "deformationsANDforces",
        ]:
            var values = session.element_response(tag, "element_deformation")
            for value in session.element_response(tag, "element_basic_force"):
                values.append(value)
            return Reply(values^)
        var deformation_response = spatial_beam_deformation_response(element_type, kind)
        if deformation_response:
            if deformation_response.value() == "":
                return Reply(List[Float64]())
            return Reply(session.element_response(tag, deformation_response.value()))
        var local_response = beam_local_response(element_type, kind)
        if local_response:
            if local_response.value() == "":
                return Reply(List[Float64]())
            return Reply(session.element_response(tag, local_response.value()))
        if element_type == "zeroLength" and kind == "globalforces":
            kind = "forces"
        if element_type in ["elasticBeamColumn2d", "forceBeamColumn2d", "dispBeamColumn2d"]:
            var resolved = planar_beam_response(element_type, kind)
            if resolved:
                kind = resolved.value()
                if kind == "":
                    return Reply(List[Float64]())
        if element_type in ["truss", "zeroLength"] and kind in [
            "defo",
            "deformation",
            "deformations",
        ]:
            kind = "basicDeformation"
        if element_type == "truss" and kind == "basicDefo":
            kind = "basicDeformation"
        if element_type == "corotTruss":
            kind = corot_truss_response(kind)
            if kind == "":
                return Reply(List[Float64]())
    var response_kind: String
    if command == "eleResponse" and element_type in [
        "zeroLengthContact2D",
        "zeroLengthContact3D",
        "zeroLengthContactNTS2D",
        "zeroLengthInterface2D",
        "zeroLengthImpact3D",
    ]:
        kind = zero_length_contact_response(
            kind, element_type not in ["zeroLengthContact3D", "zeroLengthImpact3D"]
        )
        if kind == "":
            return Reply(List[Float64]())
        if kind != "force":
            return Reply(session.element_response(tag, kind))
    if command == "eleResponse" and element_type == "zeroLengthRocking":
        kind = zero_length_rocking_response(kind)
        if kind == "":
            return Reply(List[Float64]())
        if kind == "basicDeformation":
            return Reply(session.element_response(tag, "rocking deformation"))
    if command == "eleResponse" and element_type == "zeroLengthContactASDimplex":
        kind = asd_zero_length_contact_response(kind)
        if kind == "":
            return Reply(List[Float64]())
        if kind != "force":
            return Reply(session.element_response(tag, "ASD contact " + kind))
    if command == "eleResponse" and element_type == "fTruss":
        kind = feap_truss_response(kind)
        if kind == "":
            return Reply(List[Float64]())
        if kind != "force":
            return Reply(session.element_response(tag, kind))
    if command == "eleResponse" and remote_element_type(element_type):
        var response = remote_response_name(element_type, kind)
        if response != "":
            return Reply(session.element_response(tag, "remote " + response))
        if kind not in ["force", "forces", "globalForce", "globalForces"]:
            return Reply(List[Float64]())
    if command == "eleResponse" and element_type in [
        "inelastic2dYS01",
        "inelastic2dYS02",
        "inelastic2dYS03",
    ]:
        return Reply()
    if command == "eleResponse" and element_type == "RockingBC":
        if kind in ["force", "forces", "globalForce", "globalForces"]:
            return Reply(session.element_response(tag, "rock force"))
        if kind in ["basicForce", "basicForces"]:
            return Reply(session.element_response(tag, "rock basicForce"))
        if kind in ["localForce", "localForces"]:
            return Reply(session.element_response(tag, "rock localForce"))
        if kind in ["sL", "slip"]:
            return Reply(session.element_response(tag, "rock sL"))
        if kind == "localDisplacements":
            return Reply(session.element_response(tag, "rock localDisplacements"))
    if command == "eleResponse" and element_type == "BeamGT":
        if kind == "material" and n >= 5:
            return Reply(session.element_response(tag, "beamGT material " + args.word(4)))
        var response = beam_gt_response_name(kind)
        if response != "":
            return Reply(session.element_response(tag, "beamGT " + response))
    if command == "eleResponse" and element_type == "WheelRail":
        if kind in ["activeData", "activeDatas"]:
            return Reply(session.element_response(tag, "wheel activeData"))
        if kind in ["contactData", "contactDatas"]:
            return Reply(session.element_response(tag, "wheel contactData"))
        if kind in ["localForce", "localForces"]:
            return Reply(session.element_response(tag, "wheel localForce"))
        return Reply()
    if command == "eleResponse" and element_type == "Inno3DPnPJoint":
        var response = inno3d_response_name(kind)
        require(response != "", "Inno3DPnPJoint response " + kind)
        if response == "spring":
            require(n == 5, "Inno3DPnPJoint spring response form")
            var spring = args.integer(3)
            require(1 <= spring <= 32, "Inno3DPnPJoint spring index")
            return Reply(session.element_response(tag, "inno spring " + args.word(4), spring - 1))
        return Reply(session.element_response(tag, "inno " + response))
    if command == "eleResponse" and element_type == "Joint3D":
        var response = joint3d_response_name(kind)
        require(n == 3 and response != "", "Joint3D element response " + kind)
        return Reply(session.element_response(tag, "joint3d " + response))
    if command == "eleResponse" and element_type == "TFPbearing" and kind in ["v", "V", "vp", "Vp"]:
        return Reply(session.element_response(tag, "tfp " + kind.lower()))
    if command == "eleResponse" and element_type == "TripleFrictionPendulumX":
        var special = sliding_response_name(kind)
        if special != "":
            return Reply(session.element_response(tag, "tfpx " + special))
    if command == "eleResponse" and element_type == "FPBearingPTV":
        var special = fp_ptv_response_name(kind)
        if special != "":
            return Reply(session.element_response(tag, "ptv " + special))
        if kind in ["localDisplacement", "localDisplacements"]:
            return Reply(session.element_response(tag, "localDisplacement"))
        if kind in [
            "deformation",
            "deformations",
            "basicDeformation",
            "basicDeformations",
            "basicDisplacement",
            "basicDisplacements",
        ]:
            return Reply(session.element_response(tag, "element_deformation"))
    if command == "eleResponse" and element_type == "ZeroLengthVG_HG":
        if kind == "material" and n == 5:
            var quantity = link_material_response(args.word(4))
            if quantity != "":
                var index: Int
                try:
                    index = args.integer(3)
                except:
                    return Reply(List[Float64]())
                return Reply(session.element_response(tag, "link material " + quantity, index))
        if n != 3:
            return Reply(List[Float64]())
        var quantity = gated_zero_length_response(kind)
        if quantity == "force":
            return Reply(session.element_response(tag, "element_force"))
        if quantity == "basicDeformation":
            return Reply(session.element_response(tag, "element_deformation"))
        if quantity == "basicForce":
            return Reply(session.element_response(tag, "element_basic_force"))
        if quantity == "zeroLength rayleigh":
            return Reply(session.element_response(tag, quantity))
        if quantity != "":
            return Reply(session.element_response(tag, "vg " + quantity))
        return Reply(List[Float64]())
    if command == "eleResponse" and element_type == "QuadBeamEmbedContact":
        if kind not in [
            "beamForce",
            "beamForces",
            "solidForce",
            "solidForces",
            "Force",
            "Forces",
            "stress",
            "stresses",
        ]:
            return Reply(List[Float64]())
        return Reply(session.element_response(tag, "quad_beam_embed " + kind))
    if (
        live
        and command == "eleResponse"
        and element_type in ["timoshenkoBeamColumn2d", "dispBeamColumnNL2d"]
    ):
        if kind in [
            "basicForce",
            "basicForces",
            "basicStiffness",
            "plasticRotation",
            "plasticDeformation",
            "integrationPoints",
            "integrationWeights",
        ]:
            require(n == 3, "eleResponse trailing arguments")
            return Reply(session.element_response(tag, kind))
        if kind == "sectionX" or (kind == "section" and n == 4):
            require(n == (5 if kind == "sectionX" else 4), "eleResponse section response form")
            var quantity = args.word(n - 1)
            require(
                quantity in ["force", "forces", "deformation", "deformations"],
                "eleResponse section response " + quantity,
            )
            var key = "section_force" if quantity in ["force", "forces"] else "section_deformation"
            var points = session.element_response(tag, "integrationPoints")
            if kind == "sectionX":
                var target = Float64(Float32(args.number(3)))
                var nearest = 0
                for i in range(1, len(points)):
                    if abs(points[i] - target) < abs(points[nearest] - target):
                        nearest = i
                return Reply(session.element_response(tag, key, nearest + 1))
            var result: List[Float64] = []
            for i in range(len(points)):
                var values = session.element_response(tag, key, i + 1)
                for value in values:
                    result.append(value)
            return Reply(result^)
        if kind in ["chordRotation", "chordDeformation"]:
            require(n == 3, "eleResponse trailing arguments")
            return Reply(session.element_response(tag, "element_deformation"))
    if (
        live
        and command == "eleResponse"
        and element_type
        in [
            "gradientInelasticBeamColumn2d",
            "gradientInelasticBeamColumn3d",
        ]
    ):
        if kind == "section":
            require(n == 5, "eleResponse section expects a section number and response")
            var quantity = args.word(4)
            require(
                quantity in ["force", "forces", "deformation", "deformations"],
                "gradient beam section response",
            )
            var key = "section force" if quantity in ["force", "forces"] else "section deformation"
            return Reply(session.element_response(tag, key, args.integer(3)))
        if kind in [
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
        ]:
            require(n == 3, "eleResponse trailing arguments")
            return Reply(session.element_response(tag, kind))
    if (
        live
        and command == "eleResponse"
        and element_type in ["elasticBeamColumnWarping", "dispBeamColumnWarping"]
    ):
        if kind in ["force", "forces", "globalForce", "globalForces"]:
            return Reply(session.element_response(tag, "element_force"))
        if (
            kind in ["basicDeformation", "chordDeformation", "chordRotation"]
            and element_type == "dispBeamColumnWarping"
        ):
            return Reply(session.element_response(tag, "basicDeformation"))
        if kind == "section" and element_type == "dispBeamColumnWarping":
            require(n == 5, "eleResponse section expects a section number and response")
            var quantity = args.word(4)
            require(
                quantity in ["force", "forces", "deformation", "deformations"],
                "FiberWarping section response",
            )
            var response = (
                "section force" if quantity in ["force", "forces"] else "section deformation"
            )
            return Reply(session.element_response(tag, response, args.integer(3)))
        return Reply(List[Float64]())
    if (
        live
        and command == "eleResponse"
        and element_type in ["elasticForceBeamColumnWarping", "forceBeamColumnWarping"]
    ):
        if kind in [
            "basicForce",
            "basicForces",
            "basicDeformation",
            "chordDeformation",
            "chordRotation",
        ]:
            require(n == 3, "eleResponse trailing arguments")
            return Reply(
                session.element_response(
                    tag,
                    "basicForce" if kind in ["basicForce", "basicForces"] else "basicDeformation",
                )
            )
        if kind == "section":
            require(n == 5, "eleResponse section expects a section number and response")
            var quantity = args.word(4)
            require(
                quantity in ["force", "forces", "deformation", "deformations"],
                "warping section response",
            )
            return Reply(
                session.element_response(
                    tag,
                    "section force" if quantity in ["force", "forces"] else "section deformation",
                    args.integer(3),
                )
            )
    if command == "eleResponse" and element_type == "elastic2dGNL":
        return Reply(List[Float64]())
    if command == "eleResponse" and element_type in ["MasonPan12", "MasonPan3D"]:
        if kind in ["force", "forces", "globalForces", "globalforces"]:
            return Reply(session.element_response(tag, "element_force"))
        var mason = masonry_response(kind, element_type == "MasonPan3D")
        if mason != "":
            return Reply(session.element_response(tag, "masonry " + mason))
        if element_type == "MasonPan3D" and kind == "material" and n == 5:
            return Reply(
                session.element_response(tag, "masonry material " + args.word(4), args.integer(3))
            )
        return Reply(List[Float64]())
    if command == "eleResponse" and element_type == "LehighJoint2D":
        if kind in [
            "globalForces",
            "globalForce",
            "localForces",
            "localForce",
            "elementForces",
            "basicForces",
            "defo",
            "Deformation",
        ]:
            return Reply(session.element_response(tag, "lehigh " + kind))
        return Reply(List[Float64]())
    if (
        command == "eleResponse"
        and element_type == "componentElement2d"
        and kind in ["hingeDefoAndForce", "hingeTangent", "basicStiffness"]
    ):
        return Reply(session.element_response(tag, kind, section, material_stress))
    if command == "eleResponse" and element_type == "pyMacro2D":
        if kind == "S":
            return Reply(List[Float64]())
        return Reply(List[Float64](length=1, fill=0.0))
    if command == "eleResponse" and element_type == "KikuchiBearing":
        response_kind = kind
    elif (
        live
        and command == "eleResponse"
        and element_type in ["BeamEndContact3D", "BeamEndContact3Dp"]
    ):
        require(
            n == 3
            and kind
            in ["forces", "force", "primaryforce", "primaryforces", "masterforce", "masterforces"],
            "eleResponse " + kind,
        )
        response_kind = kind
    elif live and command == "eleResponse" and element_type in ["BeamContact3D", "BeamContact3Dp"]:
        require(n == 3, "eleResponse trailing arguments")
        response_kind = kind
    elif (
        live
        and command == "eleResponse"
        and element_type in ["quadWithSensitivity", "bbarBrickWithSensitivity"]
    ):
        if kind in ["material", "integrPoint"]:
            expect(n == 5, "solid integration point response")
            section = args.integer(3)
            response_kind = "sensitivity_solid_material " + args.word(4)
        elif kind in ["force", "forces"]:
            response_kind = "element_force"
        else:
            response_kind = "sensitivity_solid " + kind
    elif live and command == "eleResponse" and element_type == "BeamContact2Dp":
        require(n == 3, "eleResponse trailing arguments")
        require(
            kind
            in [
                "forces",
                "force",
                "frictionforce",
                "frictionforces",
                "forcescalar",
                "forcescalars",
                "masterforce",
                "masterforces",
                "primaryforce",
                "primaryforces",
                "gap",
            ],
            "eleResponse " + kind,
        )
        response_kind = kind
    elif kind in ["forces", "force", "globalForce", "globalForces"]:
        require(command == "eleForce" or n == 3, "eleResponse trailing arguments")
        response_kind = "element_force"
    elif live and element_type == "TPB1D" and kind == "material":
        if n == 6 and args.token(3) in ["material", "component"]:
            section = 1 + args.integer(4)
            if section < 2 or section > 11:
                return Reply(List[Float64]())
        elif n != 4:
            return Reply(List[Float64]())
        response_kind = "tpb_material " + args.word(n - 1)
    elif live and element_type == "N4BiaxialTruss":
        if kind in ["material", "-material"]:
            if n not in [4, 5] or (n == 5 and args.token(3) != "1"):
                return Reply(List[Float64]())
            var name = n4_material_response_name(args.word(n - 1))
            if name == "":
                return Reply(List[Float64]())
            section = 1
            response_kind = "n4_material " + name
        else:
            if auxiliary_truss_response(kind, False) == "":
                return Reply(List[Float64]())
            response_kind = "n4_scalar"
    elif live and element_type in ["multipleShearSpring", "multipleNormalSpring"]:
        require(n == 3, "eleResponse trailing arguments")
        require(
            kind
            in [
                "basicForce",
                "basicForces",
                "localForce",
                "localForces",
                "localDisplacement",
                "localDisplacements",
                "deformation",
                "deformations",
                "basicDeformation",
                "basicDeformations",
                "basicDisplacement",
                "basicDisplacements",
            ],
            "eleResponse " + kind,
        )
        response_kind = kind
    elif live and element_type == "twoNodeLinkSection":
        if kind == "section":
            require(n == 4, "twoNodeLinkSection section response takes no integration point")
            kind = args.word(3)
            require(kind in ["force", "forces", "deformation", "deformations"], "section response")
        else:
            require(n == 3, "eleResponse trailing arguments")
            require(
                kind
                in [
                    "basicForce",
                    "basicForces",
                    "localForce",
                    "localForces",
                    "localDisplacement",
                    "localDisplacements",
                    "deformation",
                    "deformations",
                    "basicDeformation",
                    "basicDeformations",
                    "basicDisplacement",
                    "basicDisplacements",
                    "defoANDforce",
                    "deformationANDforce",
                    "deformationsANDforces",
                    "xaxis",
                    "yaxis",
                    "zaxis",
                ],
                "eleResponse " + kind,
            )
        response_kind = kind
    elif (
        live
        and element_type in ["YamamotoBiaxialHDR", "elastomericBearingBoucWenMod"]
        and kind in ["localDisplacement", "localDisplacements"]
    ):
        require(n == 3, "eleResponse trailing arguments")
        response_kind = "localDisplacement"
    elif (
        live
        and command == "eleResponse"
        and element_type == "elastomericBearingBoucWenMod"
        and kind in ["hystereticParameter", "hystParameter", "hystereticParam", "hystParam", "z"]
    ):
        response_kind = "z"
    elif live and kind in ["localForce", "localForces"]:
        require(n == 3, "eleResponse trailing arguments")
        response_kind = "element_local_force"
    elif (
        live
        and kind in ["material", "-material"]
        and n in [4, 5]
        and (
            hysteretic_sm_response_name(args.word(n - 1))
            or canonical_uniaxial_response(args.word(n - 1))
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
        )
    ):
        require(
            element_type
            in ["truss", "corotTruss"] if n
            == 4 else element_type
            in ["truss", "corotTruss", "zeroLength", "twoNodeLink"],
            "eleResponse uniaxial material response",
        )
        section = args.integer(3) if n == 5 else 1
        response_kind = canonical_uniaxial_response(args.word(n - 1))
    elif live and kind in ["axialForce", "material"]:
        require(element_type in ["truss", "corotTruss"], "eleResponse " + kind)
        material_stress = kind == "material"
        require(
            (material_stress and n == 4 and args.word(3) == "stress")
            or (not material_stress and n == 3),
            "eleResponse " + kind,
        )
        response_kind = "element_basic_force"
    elif live and kind in ["basicForce", "basicForces"]:
        require(n == 3, "eleResponse trailing arguments")
        response_kind = "element_basic_force"
    elif (
        kind in ["deformation", "deformations", "basicDisplacements"]
        and live
        and element_type in ["YamamotoBiaxialHDR", "elastomericBearingBoucWenMod"]
    ):
        require(n == 3, "eleResponse trailing arguments")
        response_kind = "element_deformation"
    elif kind in [
        "basicDeformation",
        "basicDeformations",
        "basicDisp",
        "basicDisplacement",
    ]:
        require(n == 3, "eleResponse trailing arguments")
        require(
            element_type
            in [
                "elasticBeamColumn2d",
                "componentElement2d",
                "forceBeamColumn2d",
                "dispBeamColumn2d",
                "timoshenkoBeamColumn2d",
                "dispBeamColumnNL2d",
            ]
            or (
                live
                and element_type
                in [
                    "truss",
                    "corotTruss",
                    "zeroLength",
                    "twoNodeLink",
                    "YamamotoBiaxialHDR",
                    "elastomericBearingBoucWenMod",
                ]
            ),
            "eleResponse " + kind + " for " + element_type,
        )
        response_kind = "element_deformation"
    elif (
        live
        and kind == "section"
        and n == 4
        and element_type
        in ["forceBeamColumn2d", "dispBeamColumn2d", "forceBeamColumn3d", "dispBeamColumn3d"]
    ):
        var quantity = composite_fiber_section_quantity(args.word(3))
        if not quantity:
            return Reply(List[Float64]())
        return Reply(session.element_response(tag, "fiber_section " + quantity, 0))
    elif (
        live
        and kind == "section"
        and n >= 6
        and (args.token(3) in ["fiber", "fiberIndex"] or args.token(4) in ["fiber", "fiberIndex"])
        and element_type
        in ["forceBeamColumn2d", "dispBeamColumn2d", "forceBeamColumn3d", "dispBeamColumn3d"]
    ):
        var all_points = not section_x and args.token(3) in ["fiber", "fiberIndex"]
        var start = 3 if all_points else 4
        var form = n - start
        var index_alias = args.token(start) == "fiberIndex"
        if form not in [3, 4, 5] or (index_alias and (form != 3 or model_dimension == 3)):
            return Reply(List[Float64]())
        var name = beam_fiber_material_response(args.word(n - 1))
        if not name:
            return Reply(List[Float64]())
        var point = 0 if all_points else section if section_x else element_response_index(args, 3)
        if point <= 0 and not all_points:
            return Reply(List[Float64]())
        if form == 3:
            return Reply(
                session.element_response(
                    tag,
                    String(
                        "section_fiber_index ", element_response_index(args, start + 1), " ", name
                    ),
                    point,
                )
            )
        var material = element_response_index(args, start + 3) if form == 5 else -1
        if form == 5 and material < 0:
            return Reply(List[Float64]())
        return Reply(
            session.element_response(
                tag,
                String(
                    "section_fiber ",
                    name,
                    " ",
                    element_response_coordinate(args, start + 1),
                    " ",
                    material,
                    " ",
                    element_response_coordinate(args, start + 2) if model_dimension == 3 else 0.0,
                ),
                point,
            )
        )
    elif live and kind == "section":
        require(
            element_type
            in [
                "forceBeamColumn2d",
                "forceBeamColumn3d",
                "dispBeamColumn2d",
                "dispBeamColumn3d",
                "timoshenkoBeamColumn2d",
                "dispBeamColumnNL2d",
                "timoshenkoBeamColumn3d",
                "dispBeamColumnNL3d",
            ],
            "eleResponse section for " + element_type,
        )
        if n != 5:
            return Reply(List[Float64]())
        if not section_x:
            section = element_response_index(args, 3)
        if section <= 0 and element_type in [
            "forceBeamColumn2d",
            "dispBeamColumn2d",
            "forceBeamColumn3d",
            "dispBeamColumn3d",
        ]:
            return Reply(List[Float64]())
        var section_kind = args.word(4)
        if element_type in [
            "forceBeamColumn2d",
            "dispBeamColumn2d",
            "forceBeamColumn3d",
            "dispBeamColumn3d",
        ]:
            var quantity = fiber_section_quantity(section_kind)
            if quantity and quantity != "forceAndDeformation":
                return Reply(session.element_response(tag, "fiber_section " + quantity, section))
        if section_kind in ["force", "forces"]:
            response_kind = "section_force"
        elif section_kind in ["deformation", "deformations"]:
            response_kind = "section_deformation"
        elif section_kind == "stiffness":
            response_kind = "section_stiffness"
        elif section_kind == "flexibility":
            response_kind = "section_flexibility"
        elif section_kind == "forceAndDeformation":
            var values = session.element_response(tag, "section_deformation", section)
            for value in session.element_response(tag, "section_force", section):
                values.append(value)
            return Reply(values^)
        else:
            return Reply(List[Float64]())
    else:
        return Reply(List[Float64]())

    var values = session.element_response(tag, response_kind, section, material_stress)
    if model_dimension == 1 and response_kind == "element_force" and len(values) == 4:
        # Some two-node elements store a padded transverse force at each node.
        values[1] = values[2]
        values.resize(2, 0.0)
    expect(dof <= len(values), "eleForce DOF out of range")
    return numeric_reply(
        values,
        dof - 1 if dof > 0 else 0,
        1 if dof > 0 else len(values),
        dof > 0,
    )


def initial_fiber_tangent(
    builder: CaseBuilder, section: SectionInput, spatial: Bool
) raises -> SectionMatrix:
    var area = 0.0
    var y_sum = 0.0
    var z_sum = 0.0
    for i in range(section.fiber_count):
        ref fiber = builder.input.fibers[section.fiber_offset + i]
        area += fiber.area
        y_sum += fiber.y * fiber.area
        z_sum += fiber.z * fiber.area
    var y_mean = y_sum / area
    var z_mean = z_sum / area
    var matrix = SectionMatrix(fill=0.0)
    var order = 3 if spatial else 2
    for i in range(section.fiber_count):
        ref fiber = builder.input.fibers[section.fiber_offset + i]
        var stiffness = initial_modulus(builder, fiber.material) * fiber.area
        var shape: SectionVector = [1.0, y_mean - fiber.y, fiber.z - z_mean, 0.0, 0.0, 0.0]
        for row in range(order):
            for col in range(order):
                matrix[6 * row + col] += stiffness * shape[row] * shape[col]
    if spatial:
        matrix[21] = section.G * section.J
    return matrix^


def initial_beam_matrix_query[
    A: CommandArgs
](builder: CaseBuilder, command: String, args: A, tag: Int, python: Bool) raises -> Reply:
    for element in builder.input.elements:
        if element.id != tag:
            continue
        for section in builder.input.sections:
            if section.id != element.section:
                continue
            if command == "sectionResponseType":
                expect(python, "unsupported command sectionResponseType")
                var codes = beam_section_index(element, section, args.integer(2))
                return section_code_reply(codes, optional_integer(args, args.count(), 3, 0))
            var elastic = section.type in ["ElasticSection2d", "ElasticSection3d"]
            var explicit_fibers = (
                section.type in ["FiberSection2d", "FiberSection3d"]
                and not section.nd_fiber
                and section.fiber_count > 0
                and section.fiber_patch_count == 0
                and section.fiber_layer_count == 0
            )
            if not elastic and not explicit_fibers:
                break
            if command == "basicStiffness":
                if element.node_count != 2:
                    break
                ref a = builder.nodes[element.node_1]
                ref b = builder.nodes[element.node_2]
                var dx = b.x - a.x
                var dy = b.y - a.y
                var dz = b.z - a.z
                var length = sqrt(dx * dx + dy * dy + dz * dz)
                if length == 0.0:
                    break
                if elastic:
                    return matrix_output_reply(
                        uniform_elastic_beam_matrix(element, section, length), python
                    )
                var codes = beam_section_index(element, section, 1)
                if len(codes) == 0:
                    break
                var spatial = section.type == "FiberSection3d"
                var tangent = initial_fiber_tangent(builder, section, spatial)
                var points = List[SectionMatrix](length=element.num_int_pts, fill=tangent)
                return matrix_output_reply(
                    integrate_beam_tangents(
                        element,
                        codes,
                        points,
                        length,
                        spatial,
                        element.type in ["forceBeamColumn2d", "forceBeamColumn3d"],
                    ),
                    python,
                )
            var codes = beam_section_index(element, section, args.integer(2))
            if len(codes) > 0:
                var tangent = elastic_section_tangent(
                    section, codes
                ) if elastic else initial_fiber_tangent(
                    builder, section, section.type == "FiberSection3d"
                )
                return matrix_output_reply(
                    section_matrix_values(
                        tangent,
                        len(codes),
                        command == "sectionFlexibility",
                    ),
                    python,
                )
            break
        return matrix_output_reply([], python)
    raise Error("unknown element " + String(tag))


def matrix_output_reply(var values: List[Float64], python: Bool) -> Reply:
    if len(values) == 0:
        return Reply() if python else Reply(0.0)
    return Reply(values^)


def section_code_reply(codes: List[Int], component: Int) -> Reply:
    if len(codes) == 0:
        return Reply()
    var names: List[String] = ["P", "MZ", "VY", "MY", "VZ", "T"]
    if 1 <= component <= len(codes):
        return Reply(names[codes[component - 1]].copy())
    var labels: List[String] = []
    for code in codes:
        labels.append(names[code].copy())
    return Reply(labels^)


def is_beam_matrix_query(command: String) -> Bool:
    return command in [
        "basicStiffness",
        "sectionStiffness",
        "sectionFlexibility",
        "sectionResponseType",
    ]


def is_element_output_query(command: String) -> Bool:
    return command in [
        "basicForce",
        "basicDeformation",
        "localForce",
        "sectionForce",
        "sectionDeformation",
    ] or is_beam_matrix_query(command)


def element_output_query[
    A: CommandArgs
](
    mut session: CaseSession,
    command: String,
    args: A,
    element_type: String,
    python: Bool,
) raises -> Reply:
    var n = args.count()
    var tag = args.integer(1)
    if is_beam_matrix_query(command):
        if command == "basicStiffness":
            return matrix_output_reply(
                session.element_response(tag, "frame_basic_stiffness"), python
            )
        expect(n >= 3, command + " expects an element and section")
        var point = args.integer(2)
        if command == "sectionResponseType":
            expect(python, "unsupported command sectionResponseType")
            var codes: List[Int] = []
            for code in session.element_response(tag, "section_codes", point):
                codes.append(Int(code))
            return section_code_reply(codes, optional_integer(args, n, 3, 0))
        var key = "section_stiffness" if command == "sectionStiffness" else "section_flexibility"
        return matrix_output_reply(session.element_response(tag, key, point), python)
    if command == "localForce":
        var values = session.element_response(tag, "element_loaded_local_force")
        var dof = optional_integer(args, n, 2, 0)
        expect(dof <= len(values) or len(values) == 0, "localForce DOF out of range")
        return numeric_reply(
            values,
            dof - 1 if dof > 0 else 0,
            len(values),
            dof > 0 and len(values) > 0,
        )
    if command == "basicForce" or command == "basicDeformation":
        var known = element_type in [
            "elasticBeamColumn2d",
            "forceBeamColumn2d",
            "dispBeamColumn2d",
            "truss",
            "corotTruss",
            "zeroLength",
            "twoNodeLink",
            "componentElement2d",
            "MasonPan12",
            "MasonPan3D",
            "RockingBC",
            "BeamGT",
            "timoshenkoBeamColumn2d",
            "dispBeamColumnNL2d",
            "gradientInelasticBeamColumn2d",
            "gradientInelasticBeamColumn3d",
            "pyMacro2D",
        ]
        known = known or (
            command == "basicDeformation"
            and element_type
            in [
                "elasticBeamColumn2d",
                "forceBeamColumn2d",
                "dispBeamColumn2d",
            ]
        )
        if not known:
            return Reply() if python else Reply(0.0)
        var query: List[CommandValue] = [
            CommandValue(String("eleResponse")),
            CommandValue(tag),
            CommandValue(command.copy()),
        ]
        var reply = element_response(
            session, "eleResponse", 3, ValueArgs(query^), 0, element_type, True
        )
        return reply^
    if python:
        expect(n >= 3, command + " expects an element, section and optional component")
    elif command == "sectionForce":
        expect(n >= 3, "sectionForce expects an element and component")
    else:
        expect(n >= 4, "sectionDeformation expects an element, section and component")
    if element_type not in [
        "forceBeamColumn2d",
        "forceBeamColumn3d",
        "dispBeamColumn2d",
        "dispBeamColumn3d",
        "timoshenkoBeamColumn2d",
        "timoshenkoBeamColumn3d",
        "dispBeamColumnNL2d",
        "dispBeamColumnNL3d",
    ]:
        return Reply() if python else Reply(0.0)
    var section = args.integer(2) if python or n >= 4 else 1
    var component = optional_integer(args, n, 3, 0) if python else args.integer(2 if n == 3 else 3)
    var key = "section_force" if command == "sectionForce" else "section_deformation"
    var values = session.element_response(tag, key, section)
    if 1 <= component <= len(values):
        return Reply(values[component - 1])
    if python:
        return Reply(values^)
    return Reply(0.0)
