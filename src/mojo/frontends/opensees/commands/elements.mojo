from .pipe_commands import pipe_element
from elements.rocking_bc import RockingBCParameters
from elements.beam_gt import BeamGTParameters
from elements.wheel_rail import WheelRailParameters
from elements.actuator_channel import AdapterProperties
from elements.pfem2d import PFEMTriangleProperties, PFEMTriangleKind
from elements.tfp_state import TFPParameters, TFPEnds
from elements.fp_ptv_state import FPPTVParameters
from elements.bearing_state import ModifiedBoucWenParameters
from elements.friction_model import FrictionModel, FrictionModelTag
from elements.triple_pendulum_thermal import SlidingSurfaceParameters
from elements.elastomeric_bearing_bouc_wen import modified_bouc_wen_stiffness
from elements.kikuchi_bearing import KikuchiOptions
from elements.beam_end_contact import EndContactProperties
from elements.zero_length_rocking import RockingProperties
from elements.tubular_joint import TubularJointProperties
from ..reply import Reply
from .absorbing_elements import absorbing_boundary, lysmer_triangle, pml_element
from elements.py_macro2d import PyMacroParameters
from std.utils import StaticTuple
from .contact_elements import contact_element, pile_toe
from .beam_integration import define_hinge_integration, define_user_hinge, define_moment_integration
from engine_api.builder.beam_integration import (
    HingeIntegration,
    RegularizedHinge,
    element_quadrature,
    hinge_quadrature,
)
from engine_api.builder.nodes import add_node
from .joint2d import damage_model, joint2d
from elements.mvlem import MVLEMFiber
from elements.multi_fp_2d import MultiFP2dParameters, MultiFPGeometry
from elements.rubber_bearing import RubberBearingParameters
from elements.yamamoto_biaxial_hdr import YamamotoBiaxialHDR
from ..args import optional_number, optional_integer
from engine_api.builder.friction import use_friction_model
from engine_api.builder.damping import has_damping
from engine_api.builder.sections import add_generated_elastic_section, add_integrated_beam_section
from elements.beam_integration import BeamPointQuadrature, beam_integration_rule
from std.collections import Set
from elements.catenary_cable import CatenaryCable
from elements.wave_boundary3d import ViscousBoundary3DProperties
from elements.fluid_structure2d import AcousticProperties
from elements.continuum import continuum_nodes, continuum_dimension
from engine_api.case_builder import CaseBuilder
from solver.run_case.input_types import SectionInput, ElementInput
from ..args import CommandArgs, integers, expect, require, doubles
from engine_api.builder.elements import (
    add_truss,
    add_section_truss,
    add_beam_section,
    add_hinge_section,
    add_block,
    append_element,
    apply_beam_transform,
    set_element_nodes,
)
from elements.force_beam_column_cbdi import CbdiSettings
from elements.inelastic_ys_beam2d import InelasticYSBeamProperties
from ..state import SectionContext


# Public Tcl aliases that select the same 3.8.0 constructor.
def canonical_element_kind(var kind: String) -> String:
    if kind == "elasticBeam":
        return "elasticBeamColumn"
    if kind in ["Shell", "shell", "shellMITC4"]:
        return "ShellMITC4"
    if kind in ["shellNL", "ShellNL", "shellMITC9"]:
        return "ShellMITC9"
    if kind in [
        "shellDKGQ",
        "shellDKGT",
        "shellNLDKGQ",
        "shellNLDKGT",
        "shellMITC4Thermal",
        "shellNLDKGQThermal",
        "shellNLDKGTThermal",
    ]:
        return "S" + String(kind[byte=1:])
    if kind == "ZeroLengthCoupled":
        return "CoupledZeroLength"
    if kind == "Tri31":
        return "tri31"
    if kind == "SSPQuad":
        return "SSPquad"
    if kind == "SSPQuadUP":
        return "SSPquadUP"
    if kind == "SSPBrick":
        return "SSPbrick"
    if kind == "SSPBrickUP":
        return "SSPbrickUP"
    if kind == "Quad3d":
        return "quad3d"
    if kind == "BeamContact2d":
        return "BeamContact2D"
    if kind == "elastomericBearing":
        return "elastomericBearingPlasticity"
    if kind == "elastomericBearingBW":
        return "elastomericBearingBoucWen"
    if kind in ["SFPBearing", "singlePFBearing", "SPFBearing"]:
        return "singleFPBearing"
    if kind in ["RJWatsonBearing", "EQSBearing"]:
        return "RJWatsonEqsBearing"
    return kind^


def handle[
    A: CommandArgs
](mut s: CaseBuilder, command: String, args: A, python: Bool) raises -> Reply:
    var n = args.count()
    if command == "damageModel":
        damage_model(s, n, args)
        return Reply()
    if command == "beamIntegration":
        define_beam_integration(s, n, args, python)
        return Reply()
    if command in ["block2D", "block3D"]:
        block(s, n, args, command == "block3D", python)
        return Reply()
    if command == "element":
        expect(n >= 2, "element expects a type")
        var kind = canonical_element_kind(args.word(1))
        if python:
            if kind in ["ModElasticBeam", "modElasticBeam"]:
                kind = "ModElasticBeam3d" if s.dimension == 3 else "ModElasticBeam2d"
            elif kind in ["E_SFI", "E_SFI_MVLEM", "E_SFI_MVLEM_3D"]:
                kind = "E_SFI_MVLEM_3D" if s.dimension == 3 else "E_SFI"
            elif kind in ["PML2DVISCOUS", "PML3DVISCOUS"]:
                require(s.dimension == (2 if kind == "PML2DVISCOUS" else 3), kind + " dimension")
                kind = "PMLVISCOUS"
            elif kind == "fTruss":
                expect(n >= 7, "fTruss expects tag, two nodes, A and E")
                require(s.dimension == 2 and s.dofs == 2, "fTruss needs 2D translation nodes")
                var element = ElementInput()
                element.id = args.integer(2)
                element.type = kind
                element.area = args.number(5)
                element.feap_modulus = args.number(6)
                set_element_nodes(s, element, integers(args, 3, 5))
                append_element(s, element^)
                return Reply()
        if kind in [
            "PFEMElement2D",
            "PFEMElement2DBuble",
            "PFEMElement2DMini",
            "PFEMElementBubble",
            "MINI",
            "PFEMElementCompressible",
        ]:
            pfem_triangle(s, args, kind, python)
            return Reply()
        if python and kind in ["Pipe", "pipe", "CurvedPipe"]:
            pipe_element(s, kind, args)
            return Reply()
        if kind == "elasticBeamColumn":
            elastic_beam(s, n, args)
            return Reply()
        if kind in ["element2dGNL", "elastic2dGNL"]:
            require(s.dimension == 2 and s.dofs == 3, "elastic2dGNL requires planar frame nodes")
            expect(n >= 8, "elastic2dGNL requires two nodes, A, E, and Iz")
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = "elastic2dGNL"
            set_element_nodes(s, element, integers(args, 3, 5))
            var modulus = args.number(6)
            var linear = (n == 9 or (python and n > 8)) and args.integer(8) == 1
            element.gnl_beam = (args.number(5) * modulus, args.number(7) * modulus, linear)
            element.do_rayleigh = True
            append_element(s, element^)
            return Reply()
        if kind in ["componentElement2d", "componentElement"]:
            component_beam(s, n, args)
            return Reply()
        if kind in ["ModElasticBeam2d", "modElasticBeam2d", "ModElasticBeam3d", "modElasticBeam3d"]:
            modified_elastic_beam(s, n, args, kind in ["ModElasticBeam3d", "modElasticBeam3d"])
            return Reply()
        if kind in ["Joint3D", "Joint3d"]:
            require(
                not python and n == 14 and s.dimension == 3 and s.dofs == 6,
                "Joint3D requires a Tcl 3D model and a valid argument form",
            )
            var center = args.integer(9)
            require(center not in s.nodes, "Joint3D center tag must be new")
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = "Joint3D"
            set_element_nodes(s, element, integers(args, 3, 9))
            element.joint_center = center
            element.joint_materials = integers(args, 10, 13)
            element.joint_large_displacement = args.integer(13)
            require(
                element.joint_large_displacement in [0, 1, 2], "Joint3D LrgDsp must be 0, 1, or 2"
            )
            var a = s.nodes[element.node_1]
            var b = s.nodes[element.node_2]
            add_node(s, center, [0.5 * (a.x + b.x), 0.5 * (a.y + b.y), 0.5 * (a.z + b.z)], 9)
            append_element(s, element^)
            return Reply()
        if kind in ["Inno3DPnPJoint", "inno3dpnpjoint"]:
            require(
                n == 40 and s.dimension == 3 and s.dofs == 6,
                "Inno3DPnPJoint expects five frame nodes and thirty-two spring materials",
            )
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = "Inno3DPnPJoint"
            set_element_nodes(s, element, integers(args, 3, 8))
            element.joint_materials = integers(args, 8, 40)
            append_element(s, element^)
            return Reply()
        if kind in ["Joint2D", "Joint2d", "joint2D"]:
            joint2d(s, n, args)
            return Reply()
        if kind == "TPB1D":
            expect(n >= 22, "TPB1D expects a tag, two nodes, direction, five triplets and weight")
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = kind
            set_element_nodes(s, element, integers(args, 3, 5))
            element.dir_count = 1
            element.dir_1 = 1 + abs(args.integer(5) - 1)
            var ndf = s.nodes[element.node_1].ndf
            expect(
                s.nodes[element.node_2].ndf == ndf and element.dir_1 <= ndf,
                "TPB1D invalid nodal direction",
            )
            element.tpb_properties = doubles(args, 6, 22)
            append_element(s, element^)
            return Reply()
        if kind in ["pyMacro2D", "PY_Macro2D"]:
            py_macro2d(s, n, args)
            return Reply()
        if kind in ["MasonPan12", "MasonPan3D"]:
            var spatial = kind == "MasonPan3D"
            require(
                (s.dimension == 3 and s.dofs == 6) if spatial else (
                    s.dimension == 2 and s.dofs == 3
                ),
                kind + " requires matching frame nodes",
            )
            expect(n == 20, kind + " requires 12 nodes, two materials, thickness and width factors")
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = kind
            set_element_nodes(s, element, integers(args, 3, 15))
            element.material_count = 2
            element.material_1 = args.integer(15)
            element.material_2 = args.integer(16)
            expect(
                element.material_1 in s.materials_state.material_tags
                and element.material_2 in s.materials_state.material_tags,
                kind + " material not found",
            )
            element.thickness = args.number(17)
            element.masonry_width_ratio = args.number(18)
            element.masonry_central_fraction = args.number(19)
            element.do_rayleigh = True
            append_element(s, element^)
            return Reply()
        if kind == "N4BiaxialTruss":
            n4_biaxial_truss(s, n, args)
            return Reply()
        if kind in ["Truss2", "CorotTruss2"]:
            truss_with_auxiliary_strain(s, n, args, kind)
            return Reply()
        if kind == "nonlinearBeamColumn":
            kind = "forceBeamColumn"
        if kind in ["ASI3D8", "AV3D4", "VS3D4"]:
            spatial_wave_element(s, n, args, kind)
            return Reply()
        if kind == "AC3D8":
            expect(n == 12 and s.dimension == 3, kind + " requires eight nodes and a material")
            var element = ElementInput()
            element.type = kind
            element.id = args.integer(2)
            set_element_nodes(s, element, integers(args, 3, 11))
            element.material = args.integer(11)
            append_element(s, element^)
            return Reply()
        if kind in ["FSIFluidElement2D", "FSIFluidBoundaryElement2D", "FSIInterfaceElement2D"]:
            acoustic_element(s, n, args, kind)
            return Reply()
        if kind in ["linearElasticSpring", "inerter"]:
            matrix_link(s, n, args, kind)
            return Reply()
        if kind in ["multipleShearSpring", "MSS", "multipleNormalSpring", "MNS"]:
            multiple_springs(s, n, args, kind in ["multipleNormalSpring", "MNS"])
            return Reply()
        if kind in [
            "zeroLength",
            "zeroLengthSection",
            "ZeroLengthVG_HG",
            "CoupledZeroLength",
            "twoNodeLink",
            "twoNodeLinkSection",
        ]:
            require(
                not python or kind != "ZeroLengthVG_HG",
                "ZeroLengthVG_HG is available in the Tcl factory",
            )
            link(s, n, args, kind)
            return Reply()
        if kind in ["ASDAbsorbingBoundary2D", "ASDAbsorbingBoundary3D"]:
            absorbing_boundary(s, n, args, kind)
            return Reply()
        if kind == "LysmerTriangle":
            lysmer_triangle(s, n, args)
            return Reply()
        if kind.upper() in ["PML", "PMLVISCOUS", "PML2D_12", "PML2D_3", "PML2D_5"]:
            pml_element(s, n, args, kind.upper())
            return Reply()
        if kind == "mixedQuad":
            kind = "bbarQuad"
        if kind == "nineNodeQuad":
            kind = "nineNodeMixedQuad"
        if kind in ["ElasticTimoshenkoBeam", "elasticTimoshenkoBeam"]:
            timoshenko_beam(s, n, args)
            return Reply()
        if kind in [
            "zeroLengthContact2D",
            "zeroLengthContact3D",
            "zeroLengthImpact3D",
            "zeroLengthContactNTS2D",
            "zeroLengthInterface2D",
        ]:
            require(n >= 3, kind + " element tag")
            contact_element(s, n, args, kind)
            return Reply()
        if kind in ["PileToe3D", "PileToe3d"]:
            pile_toe(s, n, args)
            return Reply()
        if kind in ["brickUP", "bbarBrickUP", "20_8_BrickUP"]:
            brick_up(s, n, args, kind)
            return Reply()
        if kind in ["SSPbrickUP", "quadUP", "9_4_QuadUP", "bbarQuadUP"]:
            soil(s, n, args, kind)
            return Reply()
        if kind == "SSPquadUP":
            ssp_quad_up(s, n, args)
            return Reply()
        if kind == "ASDEmbeddedNodeElement":
            embedded_node(s, n, args)
            return Reply()
        if kind == "zeroLengthContactASDimplex":
            asd_contact(s, n, args)
            return Reply()
        if kind == "zeroLengthND":
            nd_link(s, n, args)
            return Reply()
        if kind in ["LehighJoint2D", "LehighJoint2d"]:
            require(s.dimension == 2 and s.dofs == 3, "LehighJoint2D requires planar frame nodes")
            expect(n >= 16, "LehighJoint2D requires four nodes and nine materials")
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = "LehighJoint2D"
            set_element_nodes(s, element, integers(args, 3, 7))
            element.joint_materials = integers(args, 7, 16)
            append_element(s, element^)
            return Reply()
        if kind == "beamColumnJoint":
            beam_column_joint(s, n, args)
            return Reply()
        if kind == "zeroLengthRocking":
            expect(
                n >= 9,
                kind + " requires two nodes, rotational stiffness, radius, angle and penalty",
            )
            var elem = ElementInput()
            elem.id = args.integer(2)
            elem.type = kind
            set_element_nodes(s, elem, integers(args, 3, 5))
            var properties = RockingProperties(
                max(0.0, args.number(5)),
                args.number(6),
                args.number(7),
                args.number(8),
                1e-8,
                1e-7,
                1e-7,
            )
            var j = 9
            while j < n:
                var flag = args.word(j)
                j += 1
                if flag == "-orient":
                    expect(j + 6 <= n, "zeroLengthRocking -orient requires two 3D vectors")
                    _ = doubles(args, j, j + 6)
                    j += 6
                elif flag in ["-xi", "-dTol", "-vTol"]:
                    expect(j < n, flag + " requires a value")
                    var value = args.number(j)
                    j += 1
                    if flag == "-xi":
                        properties.smoothing = value
                    elif flag == "-dTol":
                        properties.displacement_tolerance = value
                    else:
                        properties.velocity_tolerance = value
            elem.rocking = properties
            append_element(s, elem^)
            return Reply()
        if kind == "AxEqDispBeamColumn2d":
            require(not python, "AxEqDispBeamColumn2d is available in the Tcl factory")
            axial_equilibrium_beam(s, n, args)
            return Reply()
        if kind == "dispBeamColumnInt":
            expect(
                n >= 9 and s.dimension == 2 and s.dofs == 3,
                "dispBeamColumnInt expects a planar beam with three DOFs per node",
            )
            var elem = ElementInput()
            elem.id = args.integer(2)
            elem.type = kind
            set_element_nodes(s, elem, integers(args, 3, 5))
            var count = args.integer(5)
            expect(1 <= count <= 10, "dispBeamColumnInt takes one to ten integration points")
            var index = 7
            if args.word(6) == "-sections":
                expect(n >= 9 + count, "dispBeamColumnInt requires one section per point")
                elem.interaction_sections = integers(args, 7, 7 + count)
                index += count
            else:
                elem.interaction_sections.resize(count, args.integer(6))
            var transform = args.integer(index)
            expect(
                transform in s.transforms and s.transforms[transform].kind == "LinearInt",
                "dispBeamColumnInt requires LinearInt transformation",
            )
            elem.interaction_offset = s.transforms[transform].offset_delta
            elem.interaction_rotation_center = args.number(index + 1)
            index += 2
            while index < n:
                if args.word(index) == "-mass":
                    expect(index + 1 < n, "-mass requires mass density")
                    elem.rho = args.number(index + 1)
                    index += 1
                index += 1
            elem.do_rayleigh = True
            append_element(s, elem^)
            return Reply()
        if kind == "MEFI":
            mefi(s, n, args)
            return Reply()
        if kind in ["elasticTubularJoint", "ElasticTubularJoint"]:
            expect(n >= 11, kind + " requires two nodes and six brace and chord properties")
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = "elasticTubularJoint"
            set_element_nodes(s, element, integers(args, 3, 5))
            element.tubular_joint = TubularJointProperties(
                args.number(5),
                args.number(6),
                args.number(7),
                args.number(8),
                args.number(9),
                args.number(10),
            )
            element.do_rayleigh = True
            append_element(s, element^)
            return Reply()
        if kind == "genericCopy":
            require(not python, "genericCopy is available in the Tcl factory")
            require(
                n >= 7 and args.word(3) == "-node" and args.word(n - 2) == "-src",
                "genericCopy expects tag -node nodeTags -src sourceTag",
            )
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = kind
            element.generic_copy_source = args.integer(n - 1)
            require(
                element.generic_copy_source in s.elements_state.element_tags,
                "genericCopy source element must already exist",
            )
            var copy_nodes = integers(args, 4, n - 2)
            if len(copy_nodes) == 1:
                require(copy_nodes[0] in s.nodes, "genericCopy node does not exist")
                element.node_1 = copy_nodes[0]
                element.node_2 = copy_nodes[0]
                element.node_count = 1
            else:
                set_element_nodes(s, element, copy_nodes)
            append_element(s, element^)
            return Reply()
        if kind == "RockingBC":
            require(
                s.dimension == 2 and s.dofs == 3 and n >= 12,
                "RockingBC requires a planar frame and ten positional inputs",
            )
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = kind
            set_element_nodes(s, element, integers(args, 3, 5))
            var tolerance = 1.0e-14
            var iterations = 100
            var bilinear_period = 1
            var relaxation = 1.0
            var min_relaxation = 0.4
            var tolerance_multiplier = 1.0
            var normal_limit = 0.1
            var tangent_limit = 10.0
            var minimum_step = 1.0e-8
            var limit_errors = False
            for i in range(12, n, 2):
                require(i + 1 < n, "RockingBC option requires a value")
                var option = args.word(i)
                if option == "-convlim":
                    tolerance = args.number(i + 1)
                elif option == "-maxtries":
                    iterations = args.integer(i + 1)
                elif option == "-useshear" or option == "-usecomstiff":
                    require(args.integer(i + 1) == 0, "RockingBC alternate tangent/shear mode")
                elif option == "-useUelNM":
                    require(args.integer(i + 1) == 1, "RockingBC alternate normal flexibility mode")
                elif option == "-blevery":
                    bilinear_period = args.integer(i + 1)
                elif option == "-af":
                    relaxation = args.number(i + 1)
                elif option == "-aflim":
                    min_relaxation = args.number(i + 1)
                elif option == "-convlimmult":
                    tolerance_multiplier = args.number(i + 1)
                elif option == "-NlimN":
                    normal_limit = args.number(i + 1)
                elif option == "-NlimT":
                    tangent_limit = args.number(i + 1)
                elif option == "-Dtlim":
                    minimum_step = args.number(i + 1)
                elif option == "-errorifNexceeds":
                    limit_errors = args.integer(i + 1) != 0
                else:
                    require(False, "RockingBC option is unavailable")
            element.rocking_bc = RockingBCParameters(
                args.integer(5),
                args.number(6),
                args.number(7),
                args.number(8),
                args.number(9),
                args.number(10),
                args.number(11),
                tolerance,
                iterations,
                bilinear_period,
                relaxation,
                min(min_relaxation, relaxation),
                tolerance_multiplier,
                normal_limit,
                tangent_limit,
                minimum_step,
                limit_errors,
            )
            append_element(s, element^)
            return Reply()
        if kind == "BeamGT":
            require(
                n == 12 and s.dimension == 2 and s.dofs == 3,
                "BeamGT requires a planar frame, three materials and four parameters",
            )
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = kind
            set_element_nodes(s, element, integers(args, 3, 5))
            element.material_1 = args.integer(5)
            element.material_2 = args.integer(6)
            element.material_3 = args.integer(7)
            element.material_count = 3
            element.beam_gt = BeamGTParameters(
                args.number(8),
                args.number(9),
                args.number(10),
                args.number(11),
            )
            append_element(s, element^)
            return Reply()
        if kind == "WheelRail":
            require(
                not python and n == 19 and s.dimension == 2 and s.dofs == 3,
                "WheelRail requires a Tcl planar frame model and positional wheel and track data",
            )
            require(
                args.word(13) == "-NodeList"
                and args.word(15) == "-DeltaYList"
                and args.word(17) == "-LocationList",
                "WheelRail list inputs",
            )
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = kind
            var nodes: List[Int] = [args.integer(6)]
            var rails = args.list(14)
            require(rails.count() >= 2, "WheelRail requires at least two rail nodes")
            nodes.extend(integers(rails, 0, rails.count()))
            set_element_nodes(s, element, nodes)
            require(args.integer(11) in s.transforms, "WheelRail transformation tag")
            var profile = args.list(16)
            var samples = args.list(18)
            element.wheel_rail = WheelRailParameters(
                args.number(3),
                args.number(4),
                args.number(5),
                args.number(7),
                args.number(8),
                args.number(9),
                args.number(10),
                args.integer(12),
                doubles(profile, 0, profile.count()),
                doubles(samples, 0, samples.count()),
            )
            append_element(s, element^)
            return Reply()
        if kind == "InertiaTruss":
            require(n == 6, "InertiaTruss expects tag, nodes and inertance")
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = kind
            set_element_nodes(s, element, integers(args, 3, 5))
            element.element_mass = args.number(5)
            append_element(s, element^)
            return Reply()
        if kind in ["Quad4FiberOverlay", "Brick8FiberOverlay"]:
            fiber_overlay(s, n, args, kind)
            return Reply()
        if kind in [
            "ShellMITC4",
            "ShellMITC4Thermal",
            "ShellDKGT",
            "ShellDKGQ",
            "ShellNLDKGQ",
            "ShellNLDKGT",
            "ShellNLDKGQThermal",
            "ShellNLDKGTThermal",
            "ShellMITC9",
            "ASDShellT3",
            "ASDShellQ4",
        ]:
            shell(s, n, args, kind)
            return Reply()
        if kind in [
            "flatSliderBearing",
            "singleFPBearing",
            "RJWatsonEqsBearing",
            "elastomericBearingPlasticity",
            "elastomericBearingBoucWen",
        ]:
            bearing(s, n, args, kind)
            return Reply()
        if kind in ["TripleFrictionPendulum", "TripleFrictionPendulumX", "MultiFP2d", "MultiFPB2d"]:
            pendulum(s, n, args, kind)
            return Reply()
        if kind == "FPBearingPTV":
            require(s.dimension == 3 and s.dofs == 6, "FPBearingPTV requires spatial frame nodes")
            expect(n >= 32, "FPBearingPTV expects 30 positional arguments")
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = kind
            set_element_nodes(s, element, integers(args, 3, 5))
            element.fp_ptv = FPPTVParameters(
                args.number(5),
                args.integer(6) == 1,
                args.number(7),
                args.integer(8) == 1,
                args.number(9),
                args.number(10),
                args.integer(11) == 1,
                args.number(12),
                args.number(14),
                args.integer(31),
            )
            element.bearing.radius = args.number(13)
            element.bearing.stiffness = args.number(15)
            element.material_count = 4
            element.material_1 = args.integer(16)
            element.material_2 = args.integer(17)
            element.material_3 = args.integer(18)
            element.material_4 = args.integer(19)
            read_orientation(element, doubles(args, 20, 26), True)
            element.shear_dist_1 = args.number(26)
            element.has_shear_dist = True
            element.do_rayleigh = args.integer(27) == 1
            element.element_mass = args.number(28)
            element.bearing.iterations = args.integer(29)
            element.bearing.tolerance = args.number(30)
            append_element(s, element^)
            return Reply()
        if kind in ["TFPbearing", "TFP", "TPFbearing", "TPF"]:
            require(
                not python or kind == "TFPbearing" or kind == "TFP",
                "TFPbearing alternate spelling is available in the Tcl factory",
            )
            require(
                n != 28, "TFPbearing requires vertical stiffness when yield displacement is present"
            )
            expect(n >= 26 and n <= 29, "TFPbearing expects 24 to 27 positional arguments")
            require(
                (s.dimension == 2 and s.dofs == 3) or (s.dimension == 3 and s.dofs == 6),
                "TFPbearing requires planar or spatial frame nodes",
            )
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = "TFPbearing"
            set_element_nodes(s, element, integers(args, 3, 5))
            var values = Array[TFPEnds, 5](fill=TFPEnds(fill=0.0))
            for i in range(5):
                for j in range(4):
                    values[i][j] = args.number(5 + 4 * i + j)
            element.tfp = TFPParameters(
                values[0].copy(),
                values[1].copy(),
                values[2].copy(),
                values[3].copy(),
                values[4].copy(),
                args.number(25),
                args.number(26) if n >= 27 else 10.0,
                args.number(27) if n == 29 else 1.0e12,
                args.number(28) if n == 29 else 1.0e12,
            )
            append_element(s, element^)
            return Reply()
        if kind == "elastomericBearingBoucWenMod":
            modified_bouc_wen_bearing(s, n, args)
            return Reply()
        if kind == "YamamotoBiaxialHDR":
            yamamoto_biaxial_hdr(s, n, args)
            return Reply()
        if kind in ["HDR", "LeadRubberX", "ElastomericX"]:
            rubber_bearing(s, n, args, kind)
            return Reply()
        if kind in ["MVLEM", "SFI_MVLEM", "E_SFI", "MVLEM_3D", "SFI_MVLEM_3D", "E_SFI_MVLEM_3D"]:
            wall(s, n, args, kind)
            return Reply()
        if kind in [
            "BeamEndContact3D",
            "BeamEndContact3d",
            "BeamEndContact3Dp",
            "BeamEndContact3dp",
        ]:
            var penalty = kind.endswith("p")
            var end = 8 if penalty else 10
            expect(
                n >= end,
                kind + " requires beam end, reference and secondary nodes and contact properties",
            )
            var elem = ElementInput()
            elem.id = args.integer(2)
            elem.type = "BeamEndContact3Dp" if penalty else "BeamEndContact3D"
            var connection: List[Int] = [args.integer(3), args.integer(5)]
            if not penalty:
                connection.append(args.integer(6))
            set_element_nodes(s, elem, connection)
            var reference = args.integer(4)
            expect(reference in s.nodes, kind + " beam reference node missing")
            var r = args.number(end - 2 if penalty else end - 3)
            var stiffness: Optional[Float64] = None
            var gap = r * 1e-6
            var force_tol = 0.0
            if penalty:
                stiffness = args.number(7)
            else:
                gap = args.number(8)
                force_tol = args.number(9)
            var active = True
            for i in range(end, n):
                active = args.integer(i) == 0
            elem.end_contact = EndContactProperties(reference, r, stiffness, gap, force_tol, active)
            append_element(s, elem^)
            return Reply()
        if kind in ["SimpleContact3D", "SimpleContact3d"]:
            expect(n == 12, "SimpleContact3D requires six nodes, material and tolerances")
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = "SimpleContact3D"
            set_element_nodes(s, element, integers(args, 3, 9))
            element.material = args.integer(9)
            element.contact_gap_tol = args.number(10)
            element.contact_force_tol = args.number(11)
            append_element(s, element^)
            return Reply()
        if kind == "QuadBeamEmbedContact":
            require(s.dimension == 2, "QuadBeamEmbedContact requires a planar model")
            expect(
                n in [12, 13],
                "QuadBeamEmbedContact requires six nodes, radius, friction and penalty",
            )
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = kind
            set_element_nodes(s, element, integers(args, 3, 9))
            var normal = args.number(11)
            element.quad_beam_embed = (
                args.number(9),
                args.number(10),
                normal,
                optional_number(args, n, 12, normal),
            )
            append_element(s, element^)
            return Reply()
        if kind in ["SimpleContact2D", "SimpleContact2d"]:
            expect(n == 10, "SimpleContact2D requires four nodes, material and tolerances")
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = "SimpleContact2D"
            set_element_nodes(s, element, integers(args, 3, 7))
            element.material = args.integer(7)
            element.contact_gap_tol = args.number(8)
            element.contact_force_tol = args.number(9)
            append_element(s, element^)
            return Reply()
        if kind in ["BeamContact3D", "BeamContact3d", "BeamContact3Dp", "BeamContact3dp"]:
            spatial_beam_contact(
                s, n, args, "BeamContact3D" if kind.lower() == "beamcontact3d" else "BeamContact3Dp"
            )
            return Reply()
        if kind == "KikuchiBearing":
            kikuchi_bearing(s, n, args)
            return Reply()
        if kind in ["BeamContact2D", "BeamContact2dp", "BeamContact2Dp"]:
            beam_contact(s, n, args, kind != "BeamContact2D")
            return Reply()
        if kind == "beamWithHinges":
            hinge_beam(s, n, args)
            return Reply()
        if kind in ["adapter", "genericClient"]:
            adapter_element(s, args, n)
            return Reply()
        if kind in ["actuator", "corotActuator"]:
            expect(n >= 7, kind + " expects tag, two nodes, EA and port")
            var element = ElementInput()
            element.id = args.integer(2)
            element.type = "corotTruss" if kind == "corotActuator" else "truss"
            set_element_nodes(s, element, integers(args, 3, 5))
            var port = args.integer(6)
            require(0 < port and port <= 65535, "invalid actuator port")
            var udp = False
            var i = 7
            while i < n:
                var option = args.word(i)
                if option == "-udp" or option == "-ssl":
                    # The pinned release uses TCP for -ssl when compiled without SSL.
                    udp = option == "-udp"
                elif option == "-rho":
                    i += 1
                    expect(i < n, "actuator -rho requires a density")
                    element.rho = args.number(i)
                elif option == "-doRayleigh":
                    element.do_rayleigh = True
                i += 1
            element.area = 1.0
            element.actuator = (port, udp, args.number(5))
            append_element(s, element^)
            return Reply()
        if kind == "gradientInelasticBeamColumn":
            gradient_beam(s, n, args, python)
            return Reply()
        if kind == "CatenaryCable":
            cable(s, n, args)
            return Reply()
        if kind in ["quadWithSensitivity", "bbarBrickWithSensitivity"]:
            sensitivity_solid(s, n, args, kind, python)
            return Reply()
        if kind in ["elasticBeamColumnWarping", "dispBeamColumnWarping"]:
            require(python, kind + " requires OpenSeesPy")
            spatial_warping_beam(s, n, args, kind)
            return Reply()
        if continuum_nodes(kind) > 0 or kind in ["quad", "stdQuad", "tri31"]:
            solid(s, n, args, kind)
            return Reply()
        if kind in [
            "forceBeamColumn",
            "forceBeamColumnCBDI",
            "forceBeamColumnCSBDI",
            "timoshenkoBeamColumn",
            "dispBeamColumnNL",
            "dispBeamColumnAsym",
            "dispBeamAsym",
            "mixedBeamColumnAsym",
            "mixedBeamAsym",
            "elasticForceBeamColumnWarping",
            "forceBeamColumnWarping",
            "dispBeamColumn",
            "dispBeamColumnThermal",
            "forceBeamColumnThermal",
            "dispBeamColumnWithSensitivity",
            "mixedBeamColumn",
            "elasticForceBeamColumn",
        ]:
            integrated_beam(s, n, args, kind, python)
            return Reply()
        var section_form = kind in [
            "trussSection",
            "TrussSection",
            "corotTrussSection",
            "CorotTrussSection",
        ]
        var linear = kind in ["truss", "Truss", "trussSection", "TrussSection"]
        require(
            section_form or linear or kind in ["corotTruss", "CorotTruss"], "element type " + kind
        )
        expect(n >= 6, kind + " requires nodes and a section or area and material")
        var tag = args.integer(2)
        var a = args.integer(3)
        var b = args.integer(4)
        var normalized = "truss" if linear else "corotTruss"
        var uses_section = section_form or n == 6 or args.token(6).startswith("-")
        var option_start = 6 if uses_section else 7
        var rho = 0.0
        var use_cmass = False
        var do_rayleigh = False
        var use_initial = True
        for i in range(option_start, n, 2):
            var option = args.word(i)
            expect(i + 1 < n, kind + " requires a value for " + option)
            if option == "-rho":
                rho = args.number(i + 1)
            elif option == "-cMass":
                use_cmass = args.integer(i + 1) != 0
            elif option == "-doRayleigh":
                do_rayleigh = args.integer(i + 1) == 1
            elif option == "-useInitialDisp" and linear and not uses_section:
                use_initial = args.integer(i + 1) != 0
            else:
                require(False, kind + " option " + option)
        if uses_section:
            add_section_truss(s, tag, a, b, args.integer(5), normalized)
        else:
            add_truss(s, tag, a, b, args.number(5), args.integer(6), normalized)
        ref element = s.input.elements[len(s.input.elements) - 1]
        element.rho = rho
        element.use_cmass = use_cmass
        element.do_rayleigh = do_rayleigh
        element.truss_use_initial_displacement = use_initial
    return Reply()


def adapter_element[A: CommandArgs](mut s: CaseBuilder, args: A, n: Int) raises:
    expect(n >= 9 and args.word(3) == "-node", "adapter expects nodes, DOFs, stiffness and port")
    var client = args.word(1) == "genericClient"
    var i = 4
    while i < n and args.word(i) not in ["-dof", "-dir"]:
        i += 1
    var nodes = integers(args, 4, i)
    expect(0 < len(nodes) and len(nodes) <= 32, "adapter expects one to 32 nodes")
    var directions = List[Int]()
    for j in range(len(nodes)):
        expect(i < n and args.word(i) in ["-dof", "-dir"], "adapter expects one DOF group per node")
        i += 1
        while i < n and args.word(i) not in ["-dof", "-dir", "-stif", "-stiff", "-server"]:
            var d = args.integer(i)
            expect(d >= 1 and d <= s.dofs, "adapter direction out of range")
            directions.append(j * s.dofs + d - 1)
            i += 1
    var size = len(directions) * len(directions)
    var stiffness = List[Float64]()
    if client:
        expect(
            size > 0 and i + 1 < n and args.word(i) == "-server",
            "genericClient expects a server port",
        )
        i += 1
    else:
        expect(
            size > 0 and i + size + 1 < n and args.word(i) in ["-stif", "-stiff"],
            "adapter stiffness matrix or port missing",
        )
        stiffness = doubles(args, i + 1, i + size + 1)
        i += size + 1
    var port = args.integer(i)
    require(0 < port and port <= 65535, "adapter port out of range")
    i += 1
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = args.word(1)
    element.do_rayleigh = client
    if len(nodes) == 1:
        require(nodes[0] in s.nodes, "adapter node not found")
        element.node_count = 1
        element.node_1 = nodes[0]
        element.node_2 = nodes[0]
    else:
        set_element_nodes(s, element, nodes)
    var udp = False
    var address = String("127.0.0.1")
    var size_hint = 256
    var mass = List[Float64]()
    while i < n:
        var option = args.word(i)
        i += 1
        if option in ["-udp", "-ssl"]:
            udp = option == "-udp"
        elif option == "-doRayleigh":
            element.do_rayleigh = True
        elif client and option == "-noRayleigh":
            element.do_rayleigh = False
        elif client and option == "-dataSize":
            expect(i < n, "genericClient data size missing")
            size_hint = args.integer(i)
            i += 1
        elif client:
            address = option.copy()
        elif option == "-mass":
            expect(i + size <= n, "adapter mass matrix is incomplete")
            mass = doubles(args, i, i + size)
            i += size
    element.adapter = AdapterProperties(
        port, udp, directions^, stiffness^, mass^, address^, size_hint
    )
    append_element(s, element^)


def component_beam[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    require(s.dimension == 2 and s.dofs == 3, "componentElement requires planar frame DOFs")
    expect(n >= 11, "componentElement expects nodes, beam properties, transform and hinges")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "componentElement2d"
    set_element_nodes(s, element, integers(args, 3, 5))
    var area = args.number(5)
    var e = args.number(6)
    var inertia = args.number(7)
    var transform = args.integer(8)
    apply_beam_transform(s, element, transform)
    element.component_offsets = s.transforms[transform].offsets
    require(
        element.geom_transf in ["Linear", "PDelta", "Corotational"],
        "componentElement coordinate transformation",
    )
    expect(e > 0.0 and inertia > 0.0, "componentElement flexural rigidity")
    element.component_stiffness = (area * e, inertia * e)
    var i = 11
    if args.token(9) in ["-k", "-stiffness"]:
        expect(n >= 12, "componentElement -stiffness expects two values")
        element.component_hinges = (max(0.0, args.number(10)), max(0.0, args.number(11)))
        i = 12
    else:
        element.material_1 = args.integer(9)
        element.material_2 = args.integer(10)
        element.material_count = 2
    element.do_rayleigh = True
    while i < n:
        if args.token(i) == "-cMass":
            element.use_cmass = True
        elif args.token(i) == "-rho":
            expect(i + 1 < n, "componentElement -rho expects a density")
            element.rho = args.number(i + 1)
            i += 1
        i += 1
    append_element(s, element^)


def modified_elastic_beam[
    A: CommandArgs
](mut s: CaseBuilder, n: Int, args: A, spatial: Bool) raises:
    var kind = args.word(1)
    var end = 18 if spatial else 12
    require(
        n >= end
        and ((s.dimension == 3 and s.dofs == 6) if spatial else (s.dimension == 2 and s.dofs == 3)),
        kind + " dimension or argument form",
    )
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "elasticBeamColumn3d" if spatial else "elasticBeamColumn2d"
    set_element_nodes(s, element, integers(args, 3, 5))
    var section = SectionInput()
    section.type = "ElasticSection3d" if spatial else "ElasticSection2d"
    section.A = args.number(5)
    section.E = args.number(6)
    if spatial:
        section.G = args.number(7)
        section.J = args.number(8)
        section.Iy = args.number(9)
        section.Iz = args.number(10)
        section.bending_y = (args.number(11), args.number(12), args.number(13))
        section.bending_z = (args.number(14), args.number(15), args.number(16))
    else:
        section.I = args.number(7)
        section.bending_z = (args.number(8), args.number(9), args.number(10))
    apply_beam_transform(s, element, args.integer(end - 1))

    var i = end
    while i < (n if spatial else n - 1):
        var option = args.word(i)
        i += 1
        if option == "-cMass" or (not spatial and option == "cMass"):
            element.use_cmass = True
        elif not spatial and option in ["-lMass", "lMass"]:
            element.use_cmass = False
        elif (spatial and option == "-mass") or (not spatial and option in ["-rho", "Rho", "-RHO"]):
            expect(i < n, kind + " expects a mass density")
            element.rho = args.number(i)
            i += 1
        elif not spatial and option.lower() in ["-alpha", "-d"]:
            var thermal_value = args.number(i)
            if option.lower() == "-alpha":
                section.beam_temperature_alpha = thermal_value
            else:
                section.beam_temperature_depth = thermal_value
            i += 1
        elif spatial:
            require(False, kind + " option " + option)
    element.section = add_beam_section(s, section^)
    append_element(s, element^)


def elastic_beam[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    var explicit_count = 12 if s.dimension == 3 else 9
    expect(
        n >= (7 if s.dimension == 3 else 9), "elasticBeamColumn expects properties and transform"
    )
    var element = ElementInput()
    element.id = args.integer(2)
    element.node_1 = args.integer(3)
    element.node_2 = args.integer(4)
    element.node_count = 2
    require(
        s.analysis_state.steps == 0 and element.id not in s.elements_state.element_tags,
        "elasticBeamColumn command order",
    )
    expect(
        element.node_1 in s.nodes and element.node_2 in s.nodes, "elasticBeamColumn node not found"
    )
    var section = SectionInput()
    var option_start = explicit_count
    if s.dimension == 3 and n < explicit_count:
        element.type = "elasticBeamColumn3d"
        element.section = args.integer(5)
        option_start = 7
    else:
        section.A = args.number(5)
        section.E = args.number(6)
        if s.dimension == 3:
            section.type = "ElasticSection3d"
            section.G = args.number(7)
            section.J = args.number(8)
            section.Iy = args.number(9)
            section.Iz = args.number(10)
            element.type = "elasticBeamColumn3d"
        else:
            section.type = "ElasticSection2d"
            section.I = args.number(7)
            element.type = "elasticBeamColumn2d"
    var transform = args.integer(option_start - 1)
    expect(transform in s.transforms, "geomTransf tag " + String(transform) + " not defined")
    apply_beam_transform(s, element, transform)
    _ = beam_options(element, n, args, option_start, False)
    if option_start == explicit_count:
        element.section = add_beam_section(s, section^)
    append_element(s, element^)


def beam_options[
    A: CommandArgs
](
    mut element: ElementInput,
    n: Int,
    args: A,
    start: Int,
    cbdi: Bool,
    mixed: Bool = False,
    elastic_force: Bool = False,
) raises -> Bool:
    var i = start
    var iterations = 10
    var tolerance = 1.0e-12
    var has_density = False
    var nonlinear = False
    while i < n:
        var option = args.token(i)
        if not has_density and option != "" and not option.startswith("-"):
            element.rho = args.number(i)
            has_density = True
        elif option == "-mass":
            expect(i + 1 < n, "elasticBeamColumn -mass expects a numeric density")
            i += 1
            element.rho = args.number(i)
            has_density = True
        elif option in ["-cMass", "cMass"] or (elastic_force and option == "-cmass"):
            element.use_cmass = True
        elif option in ["-lMass", "lMass"]:
            element.use_cmass = False
        elif element.disp_asym_center and option == "-shearCenter":
            expect(i + 2 < n, "-shearCenter expects y and z offsets")
            element.disp_asym_center = SIMD[DType.float64, 2](
                args.number(i + 1), args.number(i + 2)
            )
            i += 2
        elif element.disp_asym_center and option == "-integration":
            expect(i + 1 < n, "-integration expects a beam integration rule")
            element.integration = args.word(i + 1)
            i += 1
        elif option == "-iter":
            expect(i + 2 < n, "beam element -iter expects max_iters tol")
            iterations = args.integer(i + 1)
            tolerance = args.number(i + 2)
            i += 2
        elif mixed and option == "-geomNonlinear":
            nonlinear = True
        elif mixed and option == "-doRayleigh":
            expect(i + 1 < n, "mixedBeamColumn -doRayleigh expects an integer")
            i += 1
            element.do_rayleigh = args.integer(i) == 1
        else:
            require(False, "beam element option " + option)
        i += 1
    if cbdi:
        expect(iterations > 0 and tolerance > 0.0, "invalid CBDI iteration limit or tolerance")
        element.cbdi = CbdiSettings(iterations, tolerance)
    elif element.type in ["forceBeamColumn2d", "forceBeamColumn3d"]:
        element.force_beam_iterations = (iterations, tolerance)
    return nonlinear


def validate_beam_rule(rule: String, count: Int) raises:
    var minimum = (
        1 if rule in ["Legendre", "Radau", "Chebyshev"] else 3 if rule == "CompositeSimpson" else 2
    )
    require(count >= minimum, rule + " integration point count")
    require(rule != "NewtonCotes" or count <= 10, "NewtonCotes integration point count")
    require(
        rule != "CompositeSimpson" or count % 2 == 1,
        rule + " integration point count",
    )


def define_beam_integration[
    A: CommandArgs
](mut s: CaseBuilder, n: Int, args: A, python: Bool) raises:
    expect(n >= 2, "beamIntegration expects a rule")
    var rule = args.word(1)
    if rule == "NewtoCotes":
        rule = "NewtonCotes"
    expect(n >= 3, "beamIntegration expects a tag")
    var tag = args.integer(2)
    expect(tag not in s.elements_state.beam_integrations, "duplicate beamIntegration tag")
    if rule == "RegularizedHinge" and python:
        expect(n >= 8, "RegularizedHinge expects a base rule, two hinge lengths and two offsets")
        var base = args.integer(3)
        expect(base in s.elements_state.beam_integrations, "unknown base integration rule")
        var sections = s.elements_state.beam_integrations[base][1].copy()
        require(2 <= len(sections) <= 18, "RegularizedHinge base point count")
        var left = sections[0]
        var right = sections[len(sections) - 1]
        sections.insert(0, left)
        sections.append(right)
        var hinge = RegularizedHinge(
            base, args.number(4), args.number(5), args.number(6), args.number(7)
        )
        s.elements_state.beam_integrations[tag] = ("Custom", sections^, BeamPointQuadrature())
        s.elements_state.regularized_hinges[tag] = hinge
        return
    if rule in [
        "HingeRadau",
        "HingeRadauTwo",
        "HingeMidpoint",
        "HingeEndpoint",
        "ConcentratedCurvature",
        "ConcentratedPlasticity",
    ]:
        define_hinge_integration(s, n, args, rule^, tag)
        return
    if rule in ["FixedLocation", "LowOrder"]:
        define_moment_integration(s, n, args, tag, rule == "FixedLocation")
        return
    if rule == "UserHinge":
        define_user_hinge(s, n, args, tag)
        return
    var custom = rule in ["UserDefined", "MidDistance"]
    require(
        custom
        or (python and rule in ["Chebyshev", "Simpson"])
        or rule
        in ["Lobatto", "Legendre", "Radau", "Trapezoidal", "NewtonCotes", "CompositeSimpson"],
        "beamIntegration rule " + rule,
    )
    expect(n >= 5, "beamIntegration expects a tag and section data")
    var points: List[Int] = []
    var quadrature = BeamPointQuadrature()
    if custom:
        var count = args.integer(3)
        require(1 <= count <= 20, rule + " integration point count")
        var end = 4 + count
        var expected = end + count * (2 if rule == "UserDefined" else 1)
        require(n == expected, rule + " integration data form")
        points = integers(args, 4, end)
        quadrature.count = count
        for i in range(count):
            quadrature.locations[i] = args.number(end + i)
        if rule == "UserDefined":
            for i in range(count):
                quadrature.weights[i] = args.number(end + count + i)
        else:
            var previous = 0.0
            for i in range(count - 1):
                var boundary = 0.5 * (quadrature.locations[i] + quadrature.locations[i + 1])
                quadrature.weights[i] = boundary - previous
                previous = boundary
            quadrature.weights[count - 1] = 1.0 - previous
        rule = "Custom"
    elif n == 5:
        var section = args.integer(3)
        var count = args.integer(4)
        validate_beam_rule(rule, count)
        require(count <= 20, "beamIntegration point count")
        points.resize(count, section)
    else:
        var count = args.integer(3)
        validate_beam_rule(rule, count)
        expect(n - 4 == count, "beamIntegration section tags do not match the point count")
        require(count <= 20, "beamIntegration point count")
        points = integers(args, 4, n)
    s.elements_state.beam_integrations[tag] = (rule^, points^, quadrature)


def inelastic_ys_beam[
    A: CommandArgs
](mut s: CaseBuilder, context: SectionContext, args: A, python: Bool) raises:
    var kind = args.word(1)
    require(not python, kind + " requires Tcl yield surface definitions")
    require(s.dimension == 2 and s.dofs == 3, "inelastic2dYS01 requires planar frame nodes")
    var asymmetric = kind == "inelastic2dYS03"
    var cyclic = kind == "inelastic2dYS02"
    expect(
        args.count() == (14 if cyclic else 13 if asymmetric else 11),
        kind + " argument count",
    )
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    set_element_nodes(s, element, integers(args, 3, 5))
    var area = args.number(5)
    var compression_area = args.number(6) if asymmetric else area
    var offset = 1 if asymmetric else 0
    var modulus = args.number(6 + offset)
    var inertia = args.number(7 + offset)
    var negative_inertia = args.number(9) if asymmetric else inertia
    require(
        min(min(area, compression_area), min(inertia, negative_inertia)) > 0.0 and modulus > 0.0,
        kind + " section stiffness",
    )
    var first = args.integer(10 if asymmetric else 8)
    var last = args.integer(11 if asymmetric else 9)
    require(
        first in context.yield_surfaces and last in context.yield_surfaces,
        kind + " requires two defined yield surfaces",
    )
    var end_i = context.yield_surfaces[first]
    var end_j = context.yield_surfaces[last]
    for evolution in [end_i.evolution, end_j.evolution]:
        for curve in [evolution.hardening_x, evolution.hardening_y]:
            if curve:
                for point in curve.value()[]:
                    require(point.stiffness >= 0.0, kind + " requires nonnegative hardening")
    var cyclic_parameters: Optional[SIMD[DType.float64, 4]] = None
    if cyclic:
        require(args.integer(10) in context.linear_cycles, "inelastic2dYS02 linear cyclic model")
        var limit = args.number(11)
        var alpha = args.number(12)
        var beta = args.number(13)
        require(
            limit > 0.0 and alpha >= 0.0 and beta >= 0.0, "inelastic2dYS02 degradation parameters"
        )
        cyclic_parameters = SIMD[DType.float64, 4](limit, alpha, beta, 0.0)
    else:
        _ = args.integer(12 if asymmetric else 10)
    element.inelastic_ys_beam = InelasticYSBeamProperties(
        area * modulus,
        inertia * modulus,
        compression_area * modulus,
        negative_inertia * modulus,
        asymmetric,
        cyclic_parameters,
        end_i,
        end_j,
    )
    append_element(s, element^)


def gradient_beam[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, python: Bool) raises:
    require(
        (s.dimension == 2 and s.dofs == 3) or (s.dimension == 3 and s.dofs == 6),
        "gradient beam requires planar or spatial frame nodes",
    )
    expect(n >= (8 if python else 13), "gradient beam argument count")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = String("gradientInelasticBeamColumn", s.dimension, "d")
    set_element_nodes(s, element, integers(args, 3, 5))
    element.do_rayleigh = True
    var transform: Int
    var length: Float64
    var i: Int
    var section_i: Int
    var section_j: Int
    var ratio_i = 0.1
    var ratio_j = 0.1
    if python:
        transform = args.integer(5)
        var tag = args.integer(6)
        require(tag in s.elements_state.beam_integrations, "gradient beam integration tag")
        ref rule = s.elements_state.beam_integrations[tag]
        require(rule[2].count == 0 and len(rule[1]) >= 2, "gradient beam integration rule")
        element.integration = rule[0]
        element.num_int_pts = len(rule[1])
        section_i = rule[1][0]
        element.section = rule[1][1]
        section_j = rule[1][element.num_int_pts - 1]
        for j in range(2, element.num_int_pts - 1):
            require(
                rule[1][j] == element.section, "gradient beam requires uniform interior sections"
            )
        length = args.number(7)
        i = 8
    else:
        element.num_int_pts = args.integer(5)
        element.section = args.integer(7)
        section_i = args.integer(6)
        section_j = args.integer(8)
        ratio_i = args.number(9)
        ratio_j = args.number(10)
        length = args.number(11)
        transform = args.integer(12)
        element.integration = "Simpson"
        i = 13
    expect(transform in s.transforms, "gradient beam transformation not found")
    ref geometry = s.transforms[transform]
    require(geometry.kind == "Linear", "gradient beam requires a Linear transformation")
    for j in range(4):
        require(geometry.offsets[j] == 0.0, "gradient beam joint offsets")
    apply_beam_transform(s, element, transform)
    var constant_h = False
    var iterations = 50
    var minimum = 1.0e-10
    var maximum = 1.0e-8
    while i < n:
        var option = args.word(i)
        if option == "-constH":
            constant_h = True
            i += 1
        elif option == "-integration" and not python:
            expect(i + 1 < n, "gradient beam integration name required")
            var name = args.word(i + 1)
            require(
                name in ["NewtonCotes", "Simpson", "Lobatto", "Legendre", "Trapezoidal"],
                "gradient beam integration " + name,
            )
            element.integration = name
            i += 2
        elif option == "-iter":
            expect(i + 3 < n, "gradient beam -iter requires count and two tolerances")
            iterations = args.integer(i + 1)
            minimum = args.number(i + 2)
            maximum = args.number(i + 3)
            i += 4
        else:
            raise Error("unsupported gradient beam option " + option)
    validate_beam_rule(element.integration, element.num_int_pts)
    require(element.num_int_pts >= 2, "gradient beam requires two or more integration points")
    require(
        length >= 0.0 and iterations > 0 and minimum > 0.0 and maximum >= minimum,
        "gradient beam characteristic length or iteration controls",
    )
    var xis: List[Float64] = []
    var weights: List[Float64] = []
    beam_integration_rule(element.integration, element.num_int_pts, xis, weights)
    for xi in xis:
        var id = (
            section_j if xi >= 1.0 - ratio_j else section_i if xi <= ratio_i else element.section
        )
        element.gradient_sections.append(id)
    element.gradient_beam = (length, constant_h, iterations, minimum, maximum)
    append_element(s, element^)


def spatial_warping_beam[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    require(s.dimension == 3 and s.dofs == 7, kind + " requires ndm=3, ndf=7")
    expect(n >= 7, kind + " expects two nodes and a beam definition")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    set_element_nodes(s, element, integers(args, 3, 5))
    var transform: Int
    if kind == "dispBeamColumnWarping":
        expect(n == 7, kind + " currently requires a massless beam")
        transform = args.integer(5)
        var rule = args.integer(6)
        require(rule in s.elements_state.beam_integrations, kind + " beamIntegration not found")
        ref definition = s.elements_state.beam_integrations[rule]
        require(definition[2].count == 0, kind + " requires standard quadrature")
        element.integration = definition[0]
        element.num_int_pts = len(definition[1])
        expect(element.num_int_pts > 0, kind + " beamIntegration has no sections")
        element.section = definition[1][0]
        for section in definition[1]:
            require(section == element.section, kind + " requires uniform sections")
        validate_beam_rule(element.integration, element.num_int_pts)
    elif n == 8:
        element.section = args.integer(5)
        transform = args.integer(6)
        element.warping_constant = args.number(7)
    else:
        expect(n == 13, kind + " expects A E G J Iy Iz transfTag Cw")
        var section = SectionInput()
        section.type = "ElasticSection3d"
        section.A = args.number(5)
        section.E = args.number(6)
        section.G = args.number(7)
        section.J = args.number(8)
        section.Iy = args.number(9)
        section.Iz = args.number(10)
        transform = args.integer(11)
        element.warping_constant = section.E * args.number(12)
        element.section = add_generated_elastic_section(s, section)
    apply_beam_transform(s, element, transform)
    append_element(s, element^)


def integrated_beam[
    A: CommandArgs
](mut s: CaseBuilder, n: Int, args: A, kind: String, python: Bool) raises:
    require(s.dimension in [2, 3], kind + " model dimension")
    expect(n >= 7, kind + " expects an integration specification")
    var element = ElementInput()
    element.id = args.integer(2)
    element.node_1 = args.integer(3)
    element.node_2 = args.integer(4)
    element.node_count = 2
    expect(element.node_1 in s.nodes and element.node_2 in s.nodes, kind + " node not found")
    var warping = kind in ["elasticForceBeamColumnWarping", "forceBeamColumnWarping"]
    require(not warping or (s.dimension == 2 and s.dofs == 4), kind + " requires ndm=2, ndf=4")
    var mixed = kind == "mixedBeamColumn"
    var elastic_force = kind == "elasticForceBeamColumn"
    var thermal_force = kind == "forceBeamColumnThermal"
    require(
        not thermal_force or (s.dofs == 3 if s.dimension == 2 else s.dofs == 6),
        kind + " requires planar or spatial frame nodes",
    )
    var csbdi = kind == "forceBeamColumnCSBDI"
    var section_shear = kind == "timoshenkoBeamColumn"
    var nonlinear_displacement = kind == "dispBeamColumnNL"
    var mixed_asymmetric = kind in ["mixedBeamColumnAsym", "mixedBeamAsym"]
    var asymmetric = mixed_asymmetric or kind in ["dispBeamColumnAsym", "dispBeamAsym"]
    require(
        not python or kind not in ["dispBeamAsym", "mixedBeamAsym"],
        "OpenSeesPy uses the full asymmetric beam command names",
    )
    require(
        not asymmetric or (s.dimension == 3 and s.dofs == 6),
        kind + " requires ndm=3, ndf=6",
    )
    # The Tcl constructor selects its generic force element in 3D.
    var spatial_tcl_fallback = nonlinear_displacement and s.dimension == 3 and not python
    require(
        not nonlinear_displacement
        or (s.dimension == 2 and s.dofs == 3)
        or (s.dimension == 3 and s.dofs == 6),
        kind + " requires ndm=2, ndf=3 or ndm=3, ndf=6",
    )
    require(
        not section_shear or (s.dofs == 3 if s.dimension == 2 else s.dofs == 6),
        kind + " requires ndm=2, ndf=3 or ndm=3, ndf=6",
    )
    require(not csbdi or (s.dimension == 2 and s.dofs == 3), kind + " requires ndm=2, ndf=3")
    var force = (
        mixed
        or elastic_force
        or warping
        or thermal_force
        or csbdi
        or spatial_tcl_fallback
        or kind in ["forceBeamColumn", "forceBeamColumnCBDI"]
    )
    element.type = ("forceBeamColumn" if force else "dispBeamColumn") + String(s.dimension) + "d"
    if section_shear:
        element.type = String("timoshenkoBeamColumn", s.dimension, "d")
    elif asymmetric:
        element.type = "mixedBeamColumnAsym3d" if mixed_asymmetric else "dispBeamColumnAsym3d"
        element.disp_asym_center = SIMD[DType.float64, 2](0.0, 0.0)
    elif nonlinear_displacement and not spatial_tcl_fallback:
        element.type = String("dispBeamColumnNL", s.dimension, "d")
    elif warping:
        element.type = kind
    element.do_rayleigh = force or mixed_asymmetric
    element.thermal_beam = thermal_force or kind == "dispBeamColumnThermal"
    require(kind != "dispBeamColumnThermal" or s.dimension == 2, kind + " model dimension")
    var rules: List[String] = [
        "Lobatto",
        "Legendre",
        "Radau",
        "Trapezoidal",
        "NewtonCotes",
        "CompositeSimpson",
    ]
    if python:
        rules.extend(["Chebyshev", "Simpson"])
    var specification = args.list_or_scalar(6)
    var transform: Int
    var options: Int
    var integration_tag: Optional[Int] = None
    if specification.count() == 1 and (n == 7 or args.token(7).startswith("-")):
        try:
            integration_tag = args.integer_token(6)
        except:
            pass
    var sections: List[Int] = []
    var pointwise_elastic_force = False
    var quadrature = BeamPointQuadrature()
    if integration_tag and integration_tag.value() in s.elements_state.beam_integrations:
        ref definition = s.elements_state.beam_integrations[integration_tag.value()]
        element.integration = definition[0]
        sections = definition[1].copy()
        quadrature = element_quadrature(s, element, integration_tag.value())
        element.section = sections[0]
        element.num_int_pts = len(sections)
        require(not asymmetric or python, kind + " Tcl positional section and transformation")
        # These rules need their actual integration weights even for a uniform
        # elastic force beam. Its closed-form stiffness assumes exact quadrature.
        if kind == "forceBeamColumn" and (
            quadrature.count > 0 or element.integration in ["Chebyshev", "Simpson"]
        ):
            pointwise_elastic_force = True
            for point in sections:
                var elastic = False
                for section in s.input.sections:
                    if section.id == point:
                        elastic = section.type == "ElasticSection" + String(s.dimension) + "d"
                        break
                pointwise_elastic_force = pointwise_elastic_force and elastic
            if pointwise_elastic_force and not quadrature.count:
                var xis: List[Float64] = []
                var weights: List[Float64] = []
                beam_integration_rule(element.integration, len(sections), xis, weights)
                quadrature.count = len(sections)
                for i in range(quadrature.count):
                    quadrature.locations[i] = xis[i]
                    quadrature.weights[i] = weights[i]
                element.integration = "Custom"
        if not (mixed or elastic_force or pointwise_elastic_force):
            require(quadrature.count == 0, kind + " custom integration")
            for section in sections:
                require(section == element.section, kind + " nonuniform sections")
        transform = args.integer(5)
        options = 7
    elif asymmetric and python:
        raise Error(kind + " requires an OpenSeesPy beamIntegration tag")
    elif (
        not python
        and s.dimension == 2
        and kind == "forceBeamColumn"
        and specification.count() == 6
        and specification.token(0) == "HingeRadauTwo"
    ):
        var section = specification.integer(1)
        require(
            section == specification.integer(3) and section == specification.integer(5),
            "HingeRadauTwo requires uniform sections",
        )
        transform = args.integer(5)
        var hinge = HingeIntegration(
            "HingeRadauTwo", specification.number(2), specification.number(4)
        )
        quadrature = hinge_quadrature(s, element, hinge)
        s.elements_state.inline_hinge_integrations[element.id] = hinge^
        element.integration = "Custom"
        element.num_int_pts = quadrature.count
        sections.resize(quadrature.count, section)
        s.elements_state.uniform_beam_sections[element.id] = section
        element.section = add_integrated_beam_section(
            s, sections, False, False, quadrature, uniform_force=True
        )
        options = 7
    elif specification.count() == 3:
        transform = args.integer(5)
        element.integration = specification.word(0)
        element.section = specification.integer(1)
        element.num_int_pts = specification.integer(2)
        options = 7
    elif n >= 9 and args.token(6) in rules:
        transform = args.integer(5)
        element.integration = args.word(6)
        element.section = args.integer(7)
        element.num_int_pts = args.integer(8)
        options = 9
    else:
        require(n >= 8, kind + " integration tag reference")
        element.integration = (
            "Lobatto" if (force and not spatial_tcl_fallback)
            or section_shear
            or asymmetric else "Legendre"
        )
        element.num_int_pts = args.integer(5)
        require(specification.count() == 1, kind + " nonuniform sections")
        element.section = args.integer(6)
        transform = args.integer(7)
        options = 8
    require(not mixed or len(sections) > 0, "mixedBeamColumn requires a beamIntegration tag")
    require(not mixed or element.num_int_pts <= 10, "mixedBeamColumn integration point count")
    expect(transform in s.transforms, "geomTransf tag " + String(transform) + " not defined")
    if warping:
        var offset = s.transforms[transform].offsets
        for i in range(4):
            require(offset[i] == 0.0, kind + " joint offsets")
    apply_beam_transform(s, element, transform)
    var nonlinear = beam_options(
        element,
        n,
        args,
        options,
        (kind == "forceBeamColumnCBDI" or csbdi) and s.dimension == 2,
        mixed or mixed_asymmetric,
        elastic_force,
    )
    if not quadrature.count:
        require(element.integration in rules, kind + " integration " + element.integration)
        validate_beam_rule(element.integration, element.num_int_pts)
    if kind in ["forceBeamColumn", "dispBeamColumn"]:
        element.beam_section_tags = sections.copy()
        if not len(sections):
            element.beam_section_tags.resize(element.num_int_pts, element.section)
    if mixed_asymmetric:
        element.use_cmass = False
    if thermal_force:
        # The factory always constructs the lumped-mass formulation.
        element.use_cmass = False
        require(element.num_int_pts <= 20, kind + " integration point count")
    if csbdi:
        element.cbdi.include_shear = True
        # Tcl constructors omit the parsed iteration settings.
        if not python:
            element.cbdi.max_iters = 10
            element.cbdi.tolerance = 1.0e-12
    if mixed or elastic_force or pointwise_elastic_force:
        if len(sections) == 0:
            require(1 <= element.num_int_pts <= 20, kind + " integration point count")
            sections.resize(element.num_int_pts, element.section)
        s.elements_state.uniform_beam_sections[element.id] = sections[0]
        element.section = add_integrated_beam_section(s, sections, mixed, nonlinear, quadrature)
        if not pointwise_elastic_force:
            element.use_cmass = False
    if kind == "dispBeamColumnWithSensitivity":
        element.sensitivity_beam_section = element.section
        element.use_cmass = False
    append_element(s, element^)


def axial_equilibrium_beam[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    require(s.dimension == 2 and s.dofs == 3, "AxEqDispBeamColumn2d requires planar frame nodes")
    expect(
        n >= 9,
        (
            "AxEqDispBeamColumn2d expects two nodes, integration points, section, transform and"
            " tolerance"
        ),
    )
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "dispBeamColumn2d"
    set_element_nodes(s, element, integers(args, 3, 5))
    element.num_int_pts = args.integer(5)
    element.section = args.integer(6)
    apply_beam_transform(s, element, args.integer(7))
    var tolerance = args.number(8)
    var iterations = 20
    element.integration = "Legendre"
    var i = 9
    while i < n:
        var option = args.word(i)
        if option == "-integration" and i + 1 < n:
            element.integration = args.word(i + 1)
            require(
                element.integration in ["Legendre", "Lobatto"], "AxEqDispBeamColumn2d integration"
            )
            i += 1
        elif option == "-iter" and i + 1 < n:
            iterations = args.integer(i + 1)
            i += 1
        elif option == "-mass" and i + 1 < n:
            require(False, "AxEqDispBeamColumn2d does not accept element mass")
        i += 1
    require(
        tolerance > 0.0 and iterations > 0, "AxEqDispBeamColumn2d tolerance and iteration count"
    )
    validate_beam_rule(element.integration, element.num_int_pts)
    element.axial_equilibrium = (tolerance, iterations)
    append_element(s, element^)


def plane_formulation(kind: String) raises -> String:
    if kind in ["PlaneStress", "PlaneStress2D"]:
        return "PlaneStress"
    if kind in ["PlaneStrain", "PlaneStrain2D"]:
        return "PlaneStrain"
    require(False, "quad formulation " + kind)
    return ""


def fiber_overlay[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    var dim = continuum_dimension(kind)
    var end = 3 + continuum_nodes(kind)
    var beta_count = 2 if dim == 2 else 4
    require(
        s.dimension == dim and s.dofs == dim and n == end + 2 + beta_count,
        kind + " dimension or fiber form",
    )
    var element = ElementInput()
    element.type = kind
    element.id = args.integer(2)
    set_element_nodes(s, element, integers(args, 3, end))
    element.material = args.integer(end)
    element.area = args.number(end + 1)
    for i in range(beta_count):
        element.overlay_betas[i] = args.number(end + 2 + i)
    append_element(s, element^)


def mefi[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    require(s.dimension == 2 and s.dofs == 3 and n >= 10, "MEFI model or fiber form")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "MEFI"
    set_element_nodes(s, element, integers(args, 3, 7))
    var fibers = args.integer(7)
    require(fibers > 0 and fibers <= n, "MEFI fiber count")
    var i = 8
    while i < n:
        var option = args.word(i)
        i += 1
        if option == "-width" or option == "-sec":
            expect(i + fibers <= n, "MEFI incomplete fiber data")
            if option == "-width":
                element.mefi_widths = doubles(args, i, i + fibers)
            else:
                element.mefi_sections = integers(args, i, i + fibers)
            i += fibers
    require(
        len(element.mefi_widths) == fibers and len(element.mefi_sections) == fibers,
        "MEFI requires fiber widths and sections",
    )
    append_element(s, element^)


def sensitivity_solid[
    A: CommandArgs
](mut s: CaseBuilder, n: Int, args: A, kind: String, python: Bool) raises:
    var quad = kind == "quadWithSensitivity"
    var dim = 2 if quad else 3
    require(s.dimension == dim and s.dofs == dim, kind + " model dimension or DOFs")
    var start = 7 if quad else 11
    expect(n >= start + (3 if quad else 1), kind + " expects connectivity and material properties")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    set_element_nodes(s, element, integers(args, 3, start))
    if quad:
        element.thickness = args.number(start)
        element.formulation = plane_formulation(args.word(start + 1))
        element.material = args.integer(start + 2)
        if python or n >= start + 7:
            element.quad_pressure = optional_number(args, n, start + 3, 0.0)
            element.quad_density = optional_number(args, n, start + 4, 0.0)
            element.quad_body_x = optional_number(args, n, start + 5, 0.0)
            element.quad_body_y = optional_number(args, n, start + 6, 0.0)
    else:
        element.material = args.integer(start)
        element.quad_body_x = optional_number(args, n, start + 1, 0.0)
        element.quad_body_y = optional_number(args, n, start + 2, 0.0)
        element.continuum_body_z = optional_number(args, n, start + 3, 0.0)
    append_element(s, element^)


def solid[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    var count = continuum_nodes(kind)
    if count > 0:
        var dim = continuum_dimension(kind)
        var surface = kind in ["SurfaceLoad", "TriSurfaceLoad"]
        require(
            s.dimension == dim and (s.dofs == dim or (surface and s.dofs == 6)),
            kind + " model dimension or DOFs",
        )
    else:
        count = 3 if kind == "tri31" else 4
    var start = 3 + count
    expect(n > start, kind + " expects connectivity and material properties")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "fourNodeQuad" if kind in ["quad", "stdQuad"] else kind
    set_element_nodes(s, element, integers(args, 3, start))
    solid_properties(element, n, args, kind, start)
    append_element(s, element^)


def solid_properties[
    A: CommandArgs
](mut element: ElementInput, n: Int, args: A, kind: String, start: Int) raises:
    var options = n - start
    if kind in ["SurfaceLoad", "TriSurfaceLoad"]:
        require(options == 1 or kind == "TriSurfaceLoad", kind + " pressure form")
        element.quad_pressure = args.number(start)
        if kind == "TriSurfaceLoad":
            element.quad_density = optional_number(args, n, start + 1, 0.0)
    elif kind in ["stdBrick", "bbarBrick", "SSPbrick"]:
        require(options in [1, 4], kind + " body force form")
        element.material = args.integer(start)
        if options > 1:
            element.quad_body_x = args.number(start + 1)
            element.quad_body_y = args.number(start + 2)
            element.continuum_body_z = args.number(start + 3)
    elif kind in ["FourNodeTetrahedron", "TenNodeTetrahedron", "20NodeBrick"]:
        require(kind == "20NodeBrick" or options in [1, 2, 3, 4], kind + " material or load form")
        element.material = args.integer(start)
        element.quad_body_x = optional_number(args, n, start + 1, 0.0)
        element.quad_body_y = optional_number(args, n, start + 2, 0.0)
        element.continuum_body_z = optional_number(args, n, start + 3, 0.0)
    elif kind == "nineNodeMixedQuad":
        element.material = args.integer(start)
        element.thickness = 1.0
        element.formulation = "PlaneStrain"
    elif kind == "bbarQuad":
        require(options in [1, 2], kind + " thickness/material form")
        element.material = args.integer(n - 1)
        element.thickness = args.number(start) if options == 2 else 1.0
        element.formulation = "PlaneStrain"
    elif kind == "SSPquad":
        require(options in [3, 5], kind + " material/formulation/thickness form")
        element.material = args.integer(start)
        element.formulation = plane_formulation(args.word(start + 1))
        element.thickness = args.number(start + 2)
        if options == 5:
            element.quad_body_x = args.number(start + 3)
            element.quad_body_y = args.number(start + 4)
    else:
        require(
            options == 3 or (options == 7 and kind not in ["tri31", "enhancedQuad"]),
            kind + " material or load form",
        )
        element.thickness = args.number(start)
        element.formulation = plane_formulation(args.word(start + 1))
        element.material = args.integer(start + 2)
        if options == 7:
            element.quad_pressure = args.number(start + 3)
            element.rho = args.number(start + 4)
            element.quad_density = element.rho
            element.quad_body_x = args.number(start + 5)
            element.quad_body_y = args.number(start + 6)


def read_orientation(mut element: ElementInput, values: List[Float64], use_x: Bool):
    if use_x:
        element.has_orient_x = True
        element.orient_x_1 = values[0]
        element.orient_x_2 = values[1]
        element.orient_x_3 = values[2]
    if len(values) == 6 or not use_x:
        var start = len(values) - 3
        element.has_orient_y = True
        element.orient_y_1 = values[start]
        element.orient_y_2 = values[start + 1]
        element.orient_y_3 = values[start + 2]


def spatial_wave_element[
    A: CommandArgs
](mut s: CaseBuilder, n: Int, args: A, kind: String,) raises:
    expect(s.dimension == 3, kind + " requires three dimensions")
    var element = ElementInput()
    element.type = kind
    element.id = args.integer(2)
    if kind == "ASI3D8":
        expect(n == 11, kind + " requires four structural and four fluid nodes")
        set_element_nodes(s, element, integers(args, 3, 11))
    elif kind == "AV3D4":
        expect(n == 8, kind + " requires four fluid nodes and a material")
        set_element_nodes(s, element, integers(args, 3, 7))
        element.material = args.integer(7)
    else:
        expect(n in [11, 12, 13], kind + " requires four nodes and boundary properties")
        set_element_nodes(s, element, integers(args, 3, 7))
        element.wave_properties = ViscousBoundary3DProperties(
            args.number(7),
            args.number(8),
            args.number(9),
            args.number(10),
            optional_number(args, n, 11, 1.33),
            optional_number(args, n, 12, 0.67),
        )
    append_element(s, element^)


def truss_with_auxiliary_strain[
    A: CommandArgs
](mut s: CaseBuilder, n: Int, args: A, kind: String,) raises:
    expect(n >= 9 and s.dimension in [1, 2, 3], kind + " requires four spatial nodes")
    var a = args.integer(5)
    var b = args.integer(6)
    expect(a in s.nodes and b in s.nodes, kind + " auxiliary nodes not found")
    var corot = kind == "CorotTruss2"
    var rho = 0.0
    var rayleigh = corot
    for i in range(9, n - 1, 2):
        var option = args.word(i)
        if option == "-rho":
            rho = args.number(i + 1)
        elif option == "-doRayleigh" and not corot:
            rayleigh = args.integer(i + 1) == 1
        else:
            require(False, kind + " option " + option)
    add_truss(
        s,
        args.integer(2),
        args.integer(3),
        args.integer(4),
        args.number(7),
        args.integer(8),
        "corotTruss" if corot else "truss",
    )
    ref element = s.input.elements[len(s.input.elements) - 1]
    element.truss_aux = (a, b)
    element.rho = rho
    element.do_rayleigh = rayleigh


def acoustic_element[
    A: CommandArgs
](mut s: CaseBuilder, n: Int, args: A, kind: String,) raises:
    var fluid = kind == "FSIFluidElement2D"
    var interface = kind == "FSIInterfaceElement2D"
    var node_end = 7 if fluid else 5
    var property_end = node_end + (1 if fluid or interface else 3)
    expect(n >= property_end and s.dimension == 2, kind + " dimensions or argument form")
    var element = ElementInput()
    element.type = kind
    element.id = args.integer(2)
    set_element_nodes(s, element, integers(args, 3, node_end))
    var first = args.number(node_end)
    element.acoustic = AcousticProperties(
        0.0 if interface else first,
        0.0 if fluid or interface else args.number(node_end + 1),
        0.0 if fluid or interface else args.number(node_end + 2),
        first if interface else 0.0,
    )
    element.thickness = 1.0
    var i = property_end
    while i < n:
        var option = args.word(i)
        i += 1
        if option == "-thickness":
            expect(i < n, kind + " requires thickness")
            element.thickness = args.number(i)
            i += 1
    append_element(s, element^)


def matrix_link[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    expect(n >= 9 and args.word(5) in ["-dir", "-dof"], kind + " requires -dir")
    var spring = kind == "linearElasticSpring"
    var split = 6
    while split < n:
        var word = args.word(split)
        if (spring and word in ["-stif", "-stiff"]) or (
            not spring and word in ["-inertance", "-inertia"]
        ):
            break
        split += 1
    var count = split - 6
    var terms = count * count
    expect(count > 0 and count <= 6 and split + 1 + terms <= n, kind + " matrix size")
    var element = ElementInput()
    element.type = kind
    element.id = args.integer(2)
    set_element_nodes(s, element, integers(args, 3, 5))
    var dirs = integers(args, 6, split)
    for dir in dirs:
        expect(dir >= 1 and dir <= s.dofs, kind + " invalid direction")
    dirs.resize(6, 0)
    element.dir_count = count
    element.dir_1 = dirs[0]
    element.dir_2 = dirs[1]
    element.dir_3 = dirs[2]
    element.dir_4 = dirs[3]
    element.dir_5 = dirs[4]
    element.dir_6 = dirs[5]
    element.link_matrix = doubles(args, split + 1, split + 1 + terms)
    var i = split + 1 + terms
    while i < n:
        var option = args.word(i)
        i += 1
        if option == "-orient":
            var values: List[Float64] = []
            while i < n and len(values) < 6:
                try:
                    values.append(args.number(i))
                except:
                    break
                i += 1
            expect(len(values) in [3, 6], kind + " invalid orientation")
            read_orientation(element, values, len(values) == 6)
        elif option == "-pDelta":
            var size = 2 if s.dimension == 2 else 4
            expect(i + size <= n, kind + " -pDelta requires ratios")
            element.has_pdelta = True
            element.pdelta_1 = args.number(i) if size == 4 else 0.0
            element.pdelta_2 = args.number(i + 1) if size == 4 else 0.0
            element.pdelta_3 = args.number(i + size - 2)
            element.pdelta_4 = args.number(i + size - 1)
            i += size
        elif option == "-damp":
            expect(i + terms <= n, kind + " damping matrix size")
            element.link_damping = doubles(args, i, i + terms)
            i += terms
        elif option == "-doRayleigh":
            element.do_rayleigh = True
        elif not spring and option == "-mass":
            expect(i < n, kind + " requires a mass value")
            element.element_mass = args.number(i)
            i += 1
        else:
            require(False, kind + " option " + option)
    append_element(s, element^)


def py_macro2d[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    require(s.dimension == 2 and s.dofs == 2, "pyMacro2D requires two-dimensional translation DOFs")
    expect(n >= 19, "pyMacro2D expects two nodes and fourteen parameters")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "pyMacro2D"
    set_element_nodes(s, element, integers(args, 3, 5))
    element.py_macro = PyMacroParameters(
        args.number(5),
        args.number(6),
        args.number(7),
        args.number(8),
        args.number(9),
        args.number(10),
        args.number(11),
        args.number(12),
        args.number(13),
        args.number(14),
        args.number(15),
        args.number(16),
        args.number(17),
        args.integer(18),
    )
    append_element(s, element^)


def n4_biaxial_truss[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    expect(n >= 9, "N4BiaxialTruss requires tag, four nodes, area and material")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "N4BiaxialTruss"
    set_element_nodes(s, element, integers(args, 3, 7))
    element.area = args.number(7)
    element.material = args.integer(8)
    expect(element.material in s.materials_state.material_tags, "N4BiaxialTruss material not found")
    var i = 9
    while i + 1 < n:
        var option = args.word(i)
        if option == "-rho":
            element.rho = args.number(i + 1)
        elif option == "-doRayleigh":
            element.do_rayleigh = args.integer(i + 1) == 1
        else:
            require(False, "N4BiaxialTruss option " + option)
        i += 2
    expect(i == n, "N4BiaxialTruss missing option value")
    append_element(s, element^)


def _tcl_link_orientation_count[A: CommandArgs](n: Int, args: A, first: Int) -> Int:
    if first + 6 <= n:
        try:
            _ = args.number(first + 3)
            return 6
        except:
            pass
    return 3


def modified_bouc_wen_bearing[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    require(
        s.dimension == 3 and s.dofs == 6, "elastomericBearingBoucWenMod requires spatial frame DOFs"
    )
    expect(n >= 20, "elastomericBearingBoucWenMod requires geometry and hysteresis parameters")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "elastomericBearingBoucWenMod"
    set_element_nodes(s, element, integers(args, 3, 5))
    element.bearing.stiffness = args.number(5)
    element.bearing.yield_force = args.number(6)
    var stiffness = modified_bouc_wen_stiffness(
        args.number(7),
        args.number(8),
        args.number(9),
        args.number(10),
        args.number(11),
        args.number(12),
        args.integer(13),
    )
    element.bearing.alpha1 = args.number(14)
    element.bearing.alpha2 = args.number(15)
    element.bearing.exponent = args.number(16)
    element.bearing.eta = args.number(17)
    element.bearing.beta = args.number(18)
    element.bearing.gamma = args.number(19)
    var pressure_scale = 0.0
    var pressure_constant = 1.0
    var temperature_scale = 1.0
    var i = 20
    while i < n:
        var option = args.token(i)
        i += 1
        if option == "-PMod":
            expect(i + 2 <= n, "elastomericBearingBoucWenMod -PMod requires two coefficients")
            pressure_scale = args.number(i)
            pressure_constant = args.number(i + 1)
            i += 2
        elif option == "-TMod":
            expect(i + 4 <= n, "elastomericBearingBoucWenMod -TMod requires four coefficients")
            # All four values are read into the same coefficient in OpenSees.
            for j in range(4):
                temperature_scale = args.number(i + j)
            i += 4
        elif option == "-shearDist":
            element.shear_dist_1 = args.number(i)
            element.has_shear_dist = True
            i += 1
        elif option == "-doRayleigh":
            element.do_rayleigh = True
        elif option == "-mass":
            element.element_mass = args.number(i)
            i += 1
        elif option == "-iter":
            element.bearing.iterations = args.integer(i)
            element.bearing.tolerance = args.number(i + 1)
            i += 2
        elif option == "-orient":
            expect(
                n - i in [3, 6],
                "elastomericBearingBoucWenMod -orient requires three or six final values",
            )
            var values: List[Float64] = []
            for j in range(i, n):
                values.append(args.number(j))
            read_orientation(element, values, len(values) == 6)
            i = n
    element.bouc_wen_mod = ModifiedBoucWenParameters(
        stiffness, pressure_scale, pressure_constant, temperature_scale
    )
    append_element(s, element^)


def yamamoto_biaxial_hdr[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    var kind = "YamamotoBiaxialHDR"
    expect(s.dimension == 3 and s.dofs == 6, kind + " requires 3D and six DOFs")
    expect(n >= 9, kind + " expects tag, nodes, model type, diameters and rubber height")
    expect(args.token(5) == "1", kind + " requires model type 1")
    var outer = args.number(6)
    var inner = args.number(7)
    var height = args.number(8)
    expect(outer > 0.0 and inner >= 0.0 and height > 0.0, kind + " invalid rubber dimensions")
    var element = ElementInput()
    element.type = kind
    element.id = args.integer(2)
    set_element_nodes(s, element, integers(args, 3, 5))
    element.do_rayleigh = True
    var rubber_scale = 1.0
    var hysteretic_scale = 1.0
    var i = 9
    while i < n:
        var option = args.word(i)
        i += 1
        if option == "-coRS":
            expect(i + 2 <= n, kind + " -coRS requires two factors")
            rubber_scale = args.number(i)
            hysteretic_scale = args.number(i + 1)
            expect(
                rubber_scale > 0.0 and hysteretic_scale > 0.0,
                kind + " -coRS factors must be positive",
            )
            i += 2
        elif option == "-orient":
            var count = _tcl_link_orientation_count(n, args, i)
            expect(i + count <= n, kind + " invalid orientation")
            read_orientation(element, doubles(args, i, i + count), count == 6)
            i += count
        elif option == "-mass":
            expect(i < n, kind + " -mass requires a value")
            element.element_mass = args.number(i)
            expect(element.element_mass > 0.0, kind + " requires positive mass")
            i += 1
        else:
            require(False, kind + " option " + option)
    element.yamamoto_hdr = YamamotoBiaxialHDR(outer, inner, height, rubber_scale, hysteretic_scale)
    append_element(s, element^)


def multiple_springs[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, normal: Bool) raises:
    var kind = "multipleNormalSpring" if normal else "multipleShearSpring"
    expect(s.dimension == 3 and s.dofs == 6, kind + " requires 3D and six DOFs")
    expect(n >= 8, kind + " requires tag, nodes, spring count, and material")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    element.spring_count = args.integer(5)
    expect(element.spring_count > 0, kind + " requires a positive spring count")
    set_element_nodes(s, element, integers(args, 3, 5))
    element.do_rayleigh = True
    element.dir_count = 6
    element.dir_1 = 1
    element.dir_2 = 2
    element.dir_3 = 3
    element.dir_4 = 4
    element.dir_5 = 5
    element.dir_6 = 6
    var circular = False
    var i = 6
    while i < n:
        var option = args.word(i)
        i += 1
        expect(i < n, kind + " missing value for " + option)
        if option == "-mat" or (option == "-nMat" and not normal):
            expect(len(element.spring_materials) == 0, kind + " requires one material option")
            var count = 1 if option == "-mat" else element.spring_count
            expect(count <= n - i, kind + " has too few material tags")
            element.spring_materials = integers(args, i, i + count)
            for tag in element.spring_materials:
                expect(tag in s.materials_state.material_tags, kind + " material not found")
            i += count
        elif option == "-orient":
            expect(not normal or not element.has_orient_y, kind + " requires one -orient")
            var count = (6 if n - i >= 6 else 3) if normal else _tcl_link_orientation_count(
                n, args, i
            )
            expect(i + count <= n, kind + " invalid orientation")
            read_orientation(element, doubles(args, i, i + count), count == 6)
            i += count
        elif option == "-mass":
            expect(not normal or element.element_mass == 0.0, kind + " requires one -mass")
            element.element_mass = args.number(i)
            expect(element.element_mass > 0.0, kind + " requires positive mass")
            i += 1
        elif option == "-lim" and not normal:
            element.spring_limit = args.number(i)
            expect(element.spring_limit >= 0.0, kind + " requires nonnegative -lim")
            i += 1
        elif option == "-lambda" and normal:
            expect(element.spring_lambda < 0.0, kind + " requires one -lambda")
            element.spring_lambda = args.number(i)
            expect(element.spring_lambda >= 0.0, kind + " requires nonnegative -lambda")
            i += 1
        elif option == "-shape" and normal:
            expect(args.word(i) == "round" and not circular, kind + " requires -shape round")
            circular = True
            i += 1
        elif option == "-size" and normal:
            expect(element.spring_diameter == 0.0, kind + " requires one -size")
            element.spring_diameter = args.number(i)
            expect(element.spring_diameter > 0.0, kind + " requires a positive diameter")
            i += 1
        else:
            require(False, kind + " option " + option)
    expect(len(element.spring_materials) > 0, kind + " requires uniaxial material")
    expect(
        not normal or (circular and element.spring_diameter > 0.0),
        kind + " requires shape and size",
    )
    append_element(s, element^)


def link[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    expect(n >= 6, kind + " expects tag, nodes and properties")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    set_element_nodes(s, element, integers(args, 3, 5))
    if kind == "zeroLengthSection":
        element.section = args.integer(5)
        var i = 6
        while i < n:
            var option = args.word(i)
            i += 1
            if option == "-orient":
                require(i + 6 <= n, "zeroLengthSection six-component orientation")
                read_orientation(element, doubles(args, i, i + 6), True)
                i += 6
            elif option == "-doRayleigh" and i < n:
                element.do_rayleigh = args.integer(i) != 0
                i += 1
    elif kind == "twoNodeLinkSection":
        element.section = args.integer(5)
        var i = 6
        while i < n:
            var option = args.word(i)
            i += 1
            if option == "-orient":
                var count = 6 if n - i >= 6 else 3
                expect(i + count <= n, kind + " invalid orientation")
                read_orientation(
                    element, doubles(args, i, i + count), count == 6 or s.dimension <= 2
                )
                i += count
            elif option == "-pDelta":
                var count = 2 if s.dimension == 2 else 4
                expect(i + count <= n, kind + " -pDelta requires ratios")
                element.has_pdelta = True
                if count == 4:
                    element.pdelta_1 = args.number(i)
                    element.pdelta_2 = args.number(i + 1)
                element.pdelta_3 = args.number(i + count - 2)
                element.pdelta_4 = args.number(i + count - 1)
                i += count
            elif option == "-shearDist":
                var count = 1 if s.dimension == 2 else 2
                expect(i + count <= n, kind + " -shearDist requires ratios")
                element.shear_dist_1 = args.number(i)
                if count == 2:
                    element.shear_dist_2 = args.number(i + 1)
                i += count
            elif option == "-doRayleigh":
                element.do_rayleigh = True
            elif option == "-mass":
                expect(i < n, kind + " -mass requires a value")
                element.element_mass = args.number(i)
                i += 1
    elif kind == "CoupledZeroLength":
        expect(n in [8, 9], kind + " expects directions and material")
        element.dir_count = 2
        element.dir_1 = args.integer(5)
        element.dir_2 = args.integer(6)
        element.material_count = 1
        element.material_1 = args.integer(7)
        element.do_rayleigh = n == 9 and args.integer(8) == 1
    else:
        var gated = kind == "ZeroLengthVG_HG"
        var flag = 6 if gated else 5
        if gated:
            require(s.dimension == 2 and s.dofs == 3, "ZeroLengthVG_HG requires planar frame nodes")
            var control = args.integer(5)
            require(control in s.nodes, "ZeroLengthVG_HG gate node not found")
            element.vertical_gate = (control, 1.0e-12)
        expect(args.word(flag) == "-mat", kind + " expects -mat")
        var split = flag + 1
        while split < n and args.token(split) not in ["-dir", "-dof"]:
            split += 1
        var count = split - flag - 1
        expect(
            split < n and count > 0 and split + count < n,
            kind + " requires one direction per material",
        )
        require(count <= 6, kind + " more than six materials")
        element.material_count = count
        element.dir_count = count
        var mats = integers(args, flag + 1, split)
        var dirs = integers(args, split + 1, split + 1 + count)
        if count >= 1:
            element.material_1 = mats[0]
            element.dir_1 = dirs[0]
        if count >= 2:
            element.material_2 = mats[1]
            element.dir_2 = dirs[1]
        if count >= 3:
            element.material_3 = mats[2]
            element.dir_3 = dirs[2]
        if count >= 4:
            element.material_4 = mats[3]
            element.dir_4 = dirs[3]
        if count >= 5:
            element.material_5 = mats[4]
            element.dir_5 = dirs[4]
        if count >= 6:
            element.material_6 = mats[5]
            element.dir_6 = dirs[5]
        var i = split + 1 + count
        while i < n:
            var option = args.word(i)
            i += 1
            if option == "-doRayleigh":
                element.do_rayleigh = True
                if kind in ["zeroLength", "ZeroLengthVG_HG"] and i < n:
                    element.do_rayleigh = args.integer(i) != 0
                    i += 1
            elif option == "-orient":
                var values: List[Float64] = []
                while i < n and len(values) < 6:
                    try:
                        values.append(args.number(i))
                    except:
                        break
                    i += 1
                if kind == "zeroLength" and s.dimension == 2:
                    expect(len(values) in [3, 6], "invalid zeroLength orientation")
                    element.has_orient_x = True
                    element.orient_x_1 = values[0]
                    element.orient_x_2 = values[1]
                    element.orient_x_3 = values[2]
                    element.has_orient_y = True
                    element.orient_y_1 = -values[1]
                    element.orient_y_2 = values[0]
                    element.orient_y_3 = 0.0
                else:
                    expect(
                        len(values) == 6 or (kind == "twoNodeLink" and len(values) == 3),
                        kind + " invalid orientation",
                    )
                    read_orientation(element, values, len(values) == 6 or s.dimension <= 2)
            elif gated and option == "-tol":
                expect(i < n, "ZeroLengthVG_HG -tol requires a value")
                element.vertical_gate = (element.vertical_gate.value()[0], args.number(i))
                i += 1
            elif kind == "zeroLength" and option == "-damp":
                expect(i < n, "zeroLength -damp requires a tag")
                element.damping_tag = args.integer(i)
                i += 1
            elif kind == "zeroLength" and option == "-dampMats":
                expect(i + count <= n, "zeroLength requires one damping material per material")
                var damping = integers(args, i, i + count)
                element.damp_material_count = count
                if count >= 1:
                    element.damp_material_1 = damping[0]
                if count >= 2:
                    element.damp_material_2 = damping[1]
                if count >= 3:
                    element.damp_material_3 = damping[2]
                if count >= 4:
                    element.damp_material_4 = damping[3]
                if count >= 5:
                    element.damp_material_5 = damping[4]
                if count >= 6:
                    element.damp_material_6 = damping[5]
                i += count
            elif kind == "twoNodeLink" and option == "-pDelta":
                var length = 2 if s.dimension == 2 else 4
                expect(i + length <= n, "twoNodeLink -pDelta requires ratios")
                element.has_pdelta = True
                element.pdelta_1 = args.number(i) if length == 4 else 0.0
                element.pdelta_2 = args.number(i + 1) if length == 4 else 0.0
                element.pdelta_3 = args.number(i + length - 2)
                element.pdelta_4 = args.number(i + length - 1)
                i += length
            elif kind == "twoNodeLink" and option == "-shearDist":
                var length = 1 if s.dimension == 2 else 2
                expect(i + length <= n, "twoNodeLink -shearDist requires ratios")
                element.has_shear_dist = True
                element.shear_dist_1 = args.number(i)
                if length == 2:
                    element.shear_dist_2 = args.number(i + 1)
                i += length
            elif kind == "twoNodeLink" and option == "-mass":
                expect(i < n, "twoNodeLink -mass requires a value")
                element.element_mass = args.number(i)
                i += 1
            else:
                require(False, kind + " option " + option)
    append_element(s, element^)


def cable[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    expect(n == 15, "CatenaryCable expects tag, nodes and cable properties")
    var element = ElementInput()
    element.type = "CatenaryCable"
    element.id = args.integer(2)
    set_element_nodes(s, element, integers(args, 3, 5))
    var values = doubles(args, 5, 13)
    element.cable = CatenaryCable(
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        args.integer(13),
        args.integer(14),
    )
    element.rho = values[6]
    append_element(s, element^)


def embedded_node[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    expect(n >= 7, "ASDEmbeddedNodeElement expects a constrained and three retained nodes")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "ASDEmbeddedNodeElement"
    var nodes = integers(args, 3, 7)
    var explicit_pressure_penalty = False
    var i = 7
    while i < n:
        var option = args.word(i)
        if option == "-rot":
            element.embedded_rotations = True
        elif option == "-p":
            element.embedded_pressure = True
        elif option in ["-K", "-KP"]:
            expect(i + 1 < n, "ASDEmbeddedNodeElement missing " + option + " value")
            i += 1
            var penalty = args.number(i)
            if option == "-K":
                element.embedded_penalty = penalty
            else:
                explicit_pressure_penalty = True
                element.embedded_pressure_penalty = penalty
        elif i == 7:
            try:
                nodes.append(Int(option))
            except:
                pass
        i += 1
    expect(
        not (element.embedded_rotations and element.embedded_pressure),
        "ASDEmbeddedNodeElement cannot combine -rot and -p",
    )
    if not explicit_pressure_penalty:
        element.embedded_pressure_penalty = element.embedded_penalty
    set_element_nodes(s, element, nodes)
    if len(nodes) == 5:
        element.solid_extra_nodes = None
        element.extra_nodes[0] = nodes[4]
    append_element(s, element^)


def nd_link[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    expect(n >= 6, "zeroLengthND expects two nodes and an nD material")
    require(n in [6, 7, 13, 14], "zeroLengthND argument form")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "zeroLengthND"
    set_element_nodes(s, element, integers(args, 3, 5))
    element.material = args.integer(5)
    var start = 6
    if n in [7, 14]:
        var material = args.integer(start)
        if material in s.materials_state.material_tags:
            element.material_1 = material
            element.material_count = 1 if material >= 0 else 0
        start += 1
    if start < n:
        require(args.word(start) == "-orient", "zeroLengthND orientation option")
        read_orientation(element, doubles(args, start + 1, n), True)
    append_element(s, element^)


def beam_column_joint[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    expect(n >= 20, "beamColumnJoint expects four nodes and 13 material tags")
    require(n in [20, 22], "beamColumnJoint height and width factor form")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "beamColumnJoint"
    set_element_nodes(s, element, integers(args, 3, 7))
    element.joint_materials = integers(args, 7, 20)
    if n == 22:
        element.joint_height_factor = args.number(20)
        element.joint_width_factor = args.number(21)
    append_element(s, element^)


def asd_contact[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    expect(n >= 8, "zeroLengthContactASDimplex expects two nodes, Kn, Kt and mu")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "zeroLengthContactASDimplex"
    set_element_nodes(s, element, integers(args, 3, 5))
    element.contact_normal_stiffness = args.number(5)
    element.contact_tangential_stiffness = args.number(6)
    element.contact_friction_ratio = args.number(7)
    element.contact_normal_x = 1.0
    var i = 8
    while i < n:
        var option = args.word(i)
        i += 1
        if option == "-orient":
            expect(i + 3 <= n, "zeroLengthContactASDimplex requires three orientation components")
            element.contact_normal_x = args.number(i)
            element.contact_normal_y = args.number(i + 1)
            element.contact_normal_z = args.number(i + 2)
            i += 3
        elif option == "-intType":
            expect(i < n, "zeroLengthContactASDimplex missing integration type")
            element.contact_implex = args.integer(i) == 1
            i += 1
    append_element(s, element^)


def ssp_quad_up[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    expect(n >= 15, "SSPquadUP expects four nodes, a material and seven fluid parameters")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "SSPquadUP"
    set_element_nodes(s, element, integers(args, 3, 7))
    element.material = args.integer(7)
    element.thickness = args.number(8)
    element.up_bulk = args.number(9)
    element.quad_density = args.number(10)
    element.up_perm_x = args.number(11)
    element.up_perm_y = args.number(12)
    element.up_void_ratio = args.number(13)
    element.up_stabilization = args.number(14)
    if n in [17, 21]:
        element.quad_body_x = args.number(15)
        element.quad_body_y = args.number(16)
    if n == 21:
        element.up_side_pressure[0] = args.number(18)
        element.up_side_pressure[1] = args.number(20)
        element.up_side_pressure[2] = args.number(17)
        element.up_side_pressure[3] = args.number(19)
    append_element(s, element^)


def soil[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    var brick = kind == "SSPbrickUP"
    var count = 8 if brick else 9 if kind == "9_4_QuadUP" else 4
    var start = 3 + count
    var required = start + (8 if brick else 6)
    if brick:
        require(n in [required, required + 3], kind + " body acceleration form")
    else:
        require(
            required <= n <= required + (3 if count == 4 else 2), kind + " fluid parameter form"
        )
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    var connectivity = integers(args, 3, start)
    set_element_nodes(s, element, connectivity)
    element.solid_extra_nodes = None
    for i in range(4, count):
        element.extra_nodes[i - 4] = connectivity[i]
    if not brick:
        element.thickness = args.number(start)
        start += 1
    element.material = args.integer(start)
    element.up_bulk = args.number(start + 1)
    element.quad_density = args.number(start + 2)
    element.up_perm_x = args.number(start + 3)
    element.up_perm_y = args.number(start + 4)
    if brick:
        element.up_perm_z = args.number(start + 5)
        element.up_void_ratio = args.number(start + 6)
        element.up_stabilization = args.number(start + 7)
    if n > required:
        element.quad_body_x = args.number(required)
    if n > required + 1:
        element.quad_body_y = args.number(required + 1)
    if n > required + 2:
        if brick:
            element.up_body_z = args.number(required + 2)
        else:
            element.quad_pressure = args.number(required + 2)
    append_element(s, element^)


def shell[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    require(s.dimension == 3 and s.dofs == 6, kind + " model dimension or DOFs")
    var triangle = kind == "ASDShellT3"
    var quadrilateral = kind == "ASDShellQ4"
    var count = 3 if kind in ["ShellDKGT", "ShellNLDKGT", "ShellNLDKGTThermal", "ASDShellT3"] else 4
    if kind == "ShellMITC9":
        count = 9
    var start = 3 + count
    expect(n > start, kind + " expects nodes and a section")
    require(n == start + 1 or triangle or quadrilateral, kind + " section or option form")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "shell" if kind in ["ShellMITC4", "shellMITC4"] else kind
    if kind in ["ShellMITC4Thermal", "shellMITC4Thermal"]:
        element.type = "ShellMITC4Thermal"
    var nodes = integers(args, 3, start)
    set_element_nodes(s, element, nodes)
    if count == 9:
        element.solid_extra_nodes = None
        for index in range(4, count):
            element.extra_nodes[index - 4] = nodes[index]
    element.section = args.integer(start)
    var i = start + 1
    while i < n:
        var option = args.word(i)
        if option in ["-corotational", "-Corotational"]:
            element.geom_transf = "Corotational"
        elif quadrilateral and option == "-noeas":
            element.shell_eas = False
        elif quadrilateral and option == "-drillingStab":
            expect(i + 1 < n, "ASDShellQ4 -drillingStab expects a factor")
            i += 1
            element.shell_drilling_stab = min(1.0, max(0.0, args.number(i)))
        elif triangle and option == "-reducedIntegration":
            element.shell_reduced = True
        elif triangle and option == "-drillingNL":
            element.shell_nonlinear_drilling = True
        elif triangle and option == "-damp":
            require(i + 1 < n, "ASDShellT3 -damp without a tag")
            i += 1
            element.damping_tag = args.integer(i)
            expect(has_damping(s, element.damping_tag), "ASDShellT3 damping tag not found")
        elif triangle and option == "-local":
            expect(i + 3 < n, "ASDShellT3 -local expects three components")
            for component in range(3):
                element.shell_local_x[component] = args.number(i + 1 + component)
            i += 3
        else:
            require(False, kind + " option " + option)
        i += 1
    append_element(s, element^)


def bearing[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    var planar = s.dimension == 2 and s.dofs == 3
    require(planar or (s.dimension == 3 and s.dofs == 6), kind + " model dimension or DOFs")
    var sliding = kind in ["flatSliderBearing", "singleFPBearing", "RJWatsonEqsBearing"]
    var single = kind == "singleFPBearing"
    var watson = kind == "RJWatsonEqsBearing"
    var bouc_wen = kind == "elastomericBearingBoucWen"
    var flags: List[String] = ["-P"]
    if watson:
        flags.append("-Vy")
        if not planar:
            flags.append("-Vz")
    if not planar:
        flags.append("-T")
        flags.append("-My")
    flags.append("-Mz")
    var start = 5 + (3 if single else 2 if sliding else 8 if bouc_wen else 5)
    expect(n >= start + 2 * len(flags), kind + " expects bearing properties and materials")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    set_element_nodes(s, element, integers(args, 3, 5))
    element.bearing.iterations = 25
    element.bearing.tolerance = 1.0e-12
    if sliding:
        element.friction = use_friction_model(s, args.integer(5))
        element.shear_dist_1 = 0.0
        element.bearing.uplift_factor = 1.0e-6 if single else 1.0e-12
        element.bearing.stiffness = args.number(start - 1)
        if single:
            element.bearing.radius = args.number(6)
    else:
        element.bearing.stiffness = args.number(5)
        element.bearing.yield_force = args.number(6)
        element.bearing.alpha1 = args.number(7)
        element.bearing.alpha2 = args.number(8)
        element.bearing.exponent = args.number(9)
        if bouc_wen:
            element.bearing.eta = args.number(10)
            element.bearing.beta = args.number(11)
            element.bearing.gamma = args.number(12)
    var materials: List[Int] = []
    for j in range(len(flags)):
        var index = start + 2 * j
        expect(args.word(index) == flags[j], kind + " requires " + flags[j] + " in material order")
        var material = args.integer(index + 1)
        expect(material in s.materials_state.material_tags, kind + " material not found")
        materials.append(material)
    element.material_count = len(materials)
    element.material_1 = materials[0]
    element.material_2 = materials[1]
    if len(materials) > 2:
        element.material_3 = materials[2]
    if len(materials) > 3:
        element.material_4 = materials[3]
    if len(materials) > 4:
        element.material_5 = materials[4]
        element.material_6 = materials[5]
    var seen = Set[String]()
    var i = start + 2 * len(flags)
    while i < n:
        var option = args.word(i)
        expect(option not in seen, kind + " duplicate option " + option)
        seen.add(option)
        i += 1
        if option == "-orient":
            var values: List[Float64] = []
            while i < n and len(values) < 6:
                try:
                    values.append(args.number(i))
                except:
                    break
                i += 1
            expect(
                len(values) == 6 or (not planar and len(values) == 3), kind + " invalid orientation"
            )
            read_orientation(element, values, len(values) == 6)
        elif option == "-doRayleigh":
            element.do_rayleigh = True
        elif option == "-inclVertDisp" and single:
            element.bearing.include_vertical = True
        elif option == "-iter" and (sliding or bouc_wen):
            expect(i + 1 < n, kind + " -iter expects maxIter and tol")
            element.bearing.iterations = args.integer(i)
            element.bearing.tolerance = args.number(i + 1)
            i += 2
        elif (
            option == "-mass"
            or option == "-shearDist"
            or (option == "-kFactUplift" and (single or watson))
        ):
            require(
                not (option == "-shearDist" and single and planar),
                "2D singleFPBearing option -shearDist",
            )
            expect(i < n, kind + " " + option + " expects a value")
            var value = args.number(i)
            if option == "-mass":
                element.element_mass = value
            elif option == "-shearDist":
                element.has_shear_dist = True
                element.shear_dist_1 = value
            else:
                element.bearing.uplift_factor = value
            i += 1
        else:
            require(False, kind + " option " + option)
    append_element(s, element^)


def pendulum_geometry(values: List[Float64], start: Int) -> MultiFPGeometry:
    var geometry = MultiFPGeometry(fill=0)
    for i in range(3):
        geometry[i] = values[start + i]
    return geometry^


def pendulum[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    expect(n >= 6, kind + " expects tag, nodes and parameters")
    var element = ElementInput()
    element.id = args.integer(2)
    set_element_nodes(s, element, integers(args, 3, 5))
    if kind == "TripleFrictionPendulumX":
        require(s.dimension == 3 and s.dofs == 6, kind + " requires 3D/6-DOF nodes")
        expect(n >= 42, kind + " expects twelve integers and 28 bearing parameters")
        element.type = kind
        # The pinned constructor passes integer inputs 4..7 to the material factory.
        var mats = integers(args, 6, 10)
        for tag in mats:
            expect(tag in s.materials_state.material_tags, kind + " material not found")
        element.material_count = 4
        element.material_1 = mats[0]
        element.material_2 = mats[1]
        element.material_3 = mats[2]
        element.material_4 = mats[3]
        _ = args.integer(10)
        require(args.number(41) >= 1 and args.number(41) <= 8, kind + " unit must be 1 to 8")
        var pressure = args.integer(11) == 1
        var temperature = args.integer(12) == 1
        var velocity = args.integer(13) == 1
        require(
            args.integer(5) == 1 or not (temperature or velocity),
            kind + " force-based slip partition is unavailable for velocity or thermal friction",
        )
        for i in range(3):
            var model = FrictionModel(FrictionModelTag.Coulomb)
            model.parameters[0] = args.number(14 + i)
            element.pendulum_friction.append(model^)
            element.triple_pendulum.lengths[i] = args.number(17 + i)
            element.triple_pendulum.limits[i] = args.number(20 + i)
        element.triple_pendulum.sliding = SlidingSurfaceParameters(
            pressure,
            temperature,
            velocity,
            args.integer(6) == 1,
            [args.number(23), args.number(24), args.number(25)],
            [0.0, args.number(26), args.number(27)],
            [args.number(33), args.number(34), args.number(35)],
            args.number(36),
            args.number(37),
            args.number(38),
            args.number(39),
            args.number(40),
            Int(args.number(41)),
        )
        element.triple_pendulum.weight = args.number(28)
        element.triple_pendulum.yield_displacement = args.number(29)
        element.triple_pendulum.tension_stiffness = args.number(30)
        element.triple_pendulum.minimum_vertical_force = args.number(31)
        element.triple_pendulum.tolerance = args.number(32)
    elif kind == "TripleFrictionPendulum":
        require(s.dimension == 3 and s.dofs == 6, kind + " model dimension or DOFs")
        expect(
            n == 23, kind + " expects three friction models, four materials and eleven parameters"
        )
        element.type = kind
        for i in range(3):
            element.pendulum_friction.append(use_friction_model(s, args.integer(5 + i)))
            element.triple_pendulum.lengths[i] = args.number(12 + i)
            element.triple_pendulum.limits[i] = args.number(15 + i)
        var mats = integers(args, 8, 12)
        for tag in mats:
            expect(tag in s.materials_state.material_tags, kind + " material not found")
        element.material_count = 4
        element.material_1 = mats[0]
        element.material_2 = mats[1]
        element.material_3 = mats[2]
        element.material_4 = mats[3]
        element.triple_pendulum.weight = args.number(18)
        element.triple_pendulum.yield_displacement = args.number(19)
        element.triple_pendulum.tension_stiffness = args.number(20)
        element.triple_pendulum.minimum_vertical_force = args.number(21)
        element.triple_pendulum.tolerance = args.number(22)
    else:
        require(s.dimension == 2 and s.dofs in [2, 3], kind + " model dimension or DOFs")
        element.type = "MultiFP2d"
        element.do_rayleigh = True
        if n == 9 and args.token(5) == "-material":
            element.material_count = 2
            element.material_1 = args.integer(6)
            element.material_2 = args.integer(7)
            expect(
                element.material_1 in s.materials_state.material_tags
                and element.material_2 in s.materials_state.material_tags,
                kind + " material not found",
            )
            element.multi_fp.append(MultiFP2dParameters(args.number(8)))
        elif n == 23 and args.token(5) == "-triple":
            var values = doubles(args, 6, n)
            element.multi_fp.append(
                MultiFP2dParameters(
                    pendulum_geometry(values, 0),
                    pendulum_geometry(values, 3),
                    pendulum_geometry(values, 6),
                    pendulum_geometry(values, 9),
                    pendulum_geometry(values, 12),
                    values[15],
                    values[16],
                )
            )
        else:
            require(False, kind + " material or triple form")
    append_element(s, element^)


def rubber_bearing[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    require(s.dimension == 3 and s.dofs == 6, kind + " model dimension or DOFs")
    var p = RubberBearingParameters()
    p.hdr = kind == "HDR"
    p.lead_core = kind == "LeadRubberX"
    var required = 22 if p.hdr else 14
    var orientation = required + 6
    var maximum = orientation + (6 if p.hdr else 16 if p.lead_core else 11)
    require(
        n == required or orientation <= n <= maximum, kind + " orientation or positional options"
    )
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    set_element_nodes(s, element, integers(args, 3, 5))
    var geometry = 5 if p.hdr else 7
    p.shear_modulus = args.number(geometry)
    p.bulk_modulus = args.number(geometry + 1)
    p.inner_diameter = args.number(geometry + 2)
    p.outer_diameter = args.number(geometry + 3)
    p.shim_thickness = args.number(geometry + 4)
    p.rubber_thickness = args.number(geometry + 5)
    p.layers = args.number(geometry + 6)
    if p.hdr:
        p.layers = Float64(Int(p.layers))
        p.cavitation = True
        p.buckling = True
        p.axial_variation = True
        for i in range(10):
            p.hdr_coefficients[i] = args.number(geometry + 7 + i)
    else:
        p.yield_force = args.number(5)
        p.post_yield_ratio = args.number(6)
    if n >= orientation:
        read_orientation(element, doubles(args, required, orientation), True)
        p.cavitation_parameter = optional_number(args, n, orientation, p.cavitation_parameter)
        p.damage_index = optional_number(args, n, orientation + 1, p.damage_index)
        p.strength_degradation = optional_number(args, n, orientation + 2, p.strength_degradation)
        if n > orientation + 3:
            element.has_shear_dist = True
            element.shear_dist_1 = args.number(orientation + 3)
        element.element_mass = optional_number(args, n, orientation + 4, 0.0)
        if p.hdr:
            p.cover = optional_number(args, n, orientation + 5, p.cover)
        else:
            p.damping = optional_number(args, n, orientation + 5, p.damping)
            p.cover = optional_number(args, n, orientation + 6, p.cover)
            var tags = orientation + 7
            if p.lead_core:
                p.lead_density = optional_number(args, n, tags, p.lead_density)
                p.lead_specific_heat = optional_number(args, n, tags + 1, p.lead_specific_heat)
                p.steel_conductivity = optional_number(args, n, tags + 2, p.steel_conductivity)
                p.steel_diffusivity = optional_number(args, n, tags + 3, p.steel_diffusivity)
                tags += 4
                p.heating = optional_integer(args, n, tags + 4, 0) == 1
            p.cavitation = optional_integer(args, n, tags, 0) == 1
            p.buckling = optional_integer(args, n, tags + 1, 0) == 1
            p.shear_variation = optional_integer(args, n, tags + 2, 0) == 1
            p.axial_variation = optional_integer(args, n, tags + 3, 0) == 1
    element.rubber_bearing.append(p^)
    append_element(s, element^)


def spatial_beam_contact[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    var penalty = kind == "BeamContact3Dp"
    var radius_index = 6 if penalty else 7
    var required = 10 if penalty else 12
    expect(
        n >= required, kind + " expects nodes, radius, transform, material and contact parameters"
    )
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    set_element_nodes(s, element, integers(args, 3, radius_index))
    element.thickness = args.number(radius_index)
    apply_beam_transform(s, element, args.integer(radius_index + 1))
    element.material = args.integer(radius_index + 2)
    if penalty:
        element.contact_normal_stiffness = args.number(9)
        element.contact_gap_tol = 1.0e-6 * element.thickness
    else:
        element.contact_gap_tol = args.number(10)
        element.contact_force_tol = args.number(11)
    for i in range(required, n):
        element.contact_initial = args.integer(i) == 0
    append_element(s, element^)


def kikuchi_bearing[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    expect(s.dimension == 3 and s.dofs == 6 and n >= 5, "KikuchiBearing requires 3D six-DOF nodes")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "KikuchiBearing"
    set_element_nodes(s, element, integers(args, 3, 5))
    var options = KikuchiOptions(
        True, 0.0, 0.0, -1.0, 0, 0, -1.0, -1.0, True, True, 0, -1.0, -1.0, 0.5, 0.5
    )
    var have_shape = False
    element.has_orient_y = True
    element.orient_y_2 = 1.0
    var i = 5
    while i < n:
        var flag = args.word(i)
        i += 1
        if flag == "-shape":
            var shape = args.word(i)
            expect(shape in ["round", "square"], "KikuchiBearing cross section shape")
            options.round = shape == "round"
            have_shape = True
            i += 1
        elif flag == "-size":
            options.size = args.number(i)
            options.rubber = args.number(i + 1)
            i += 2
        elif flag == "-nMSS":
            options.shear_count = args.integer(i)
            i += 1
        elif flag == "-nMNS":
            options.normal_count = args.integer(i)
            i += 1
        elif flag == "-matMSS":
            element.material = args.integer(i)
            i += 1
        elif flag == "-matMNS":
            element.material_count = 1
            element.material_1 = args.integer(i)
            i += 1
        elif flag == "-totalHeight":
            options.height = args.number(i)
            expect(options.height > 0.0, "invalid KikuchiBearing " + flag)
            i += 1
        elif flag == "-limDisp":
            options.limit_disp = args.number(i)
            expect(options.limit_disp >= 0.0, "invalid KikuchiBearing " + flag)
            i += 1
        elif flag == "-lambda":
            options.distribution = args.number(i)
            expect(options.distribution >= 0.0, "invalid KikuchiBearing " + flag)
            i += 1
        elif flag == "-mass":
            element.rho = args.number(i)
            expect(element.rho > 0.0, "invalid KikuchiBearing " + flag)
            i += 1
        elif flag == "-noPDInput":
            options.p_delta = False
        elif flag == "-noTilt":
            options.tilt = False
        elif flag == "-adjustPDOutput":
            options.moment_i = args.number(i)
            options.moment_j = args.number(i + 1)
            expect(
                options.moment_i > 0.0 and options.moment_j > 0.0, "invalid KikuchiBearing " + flag
            )
            i += 2
        elif flag == "-doBalance":
            options.outer_tolerance = args.number(i)
            options.inner_tolerance = args.number(i + 1)
            options.balance = args.integer(i + 2)
            expect(
                options.balance > 0
                and options.inner_tolerance > 0.0
                and options.outer_tolerance > 0.0,
                "invalid KikuchiBearing " + flag,
            )
            i += 3
        elif flag == "-orient":
            var end = i
            while end < n:
                try:
                    _ = args.number(end)
                    end += 1
                except:
                    break
            expect(end - i in [3, 6], "KikuchiBearing orientation requires three or six components")
            read_orientation(element, doubles(args, i, end), end - i == 6)
            i = end
        else:
            raise Error("unsupported KikuchiBearing option " + flag)
    expect(
        have_shape
        and options.size > 0
        and options.rubber > 0
        and options.shear_count > 0
        and options.normal_count > 0
        and element.material >= 0
        and element.material_count == 1,
        "KikuchiBearing requires shape, positive size and spring counts, and two materials",
    )
    element.kikuchi = options
    append_element(s, element^)


def beam_contact[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, penalty: Bool) raises:
    var element = ElementInput()
    element.id = args.integer(2)
    if penalty:
        expect(n >= 9, "BeamContact2Dp expects three nodes, material, width and penalty")
        element.type = "BeamContact2Dp"
        set_element_nodes(s, element, integers(args, 3, 6))
        element.material = args.integer(6)
        element.thickness = args.number(7)
        element.contact_normal_stiffness = args.number(8)
        element.contact_gap_tol = 1.0e-10
        for i in range(9, n):
            element.contact_initial = args.integer(i) == 0
    else:
        expect(n in [11, 12], "BeamContact2D expects four nodes, material, width and tolerances")
        element.type = "BeamContact2D"
        set_element_nodes(s, element, integers(args, 3, 7))
        element.material = args.integer(7)
        element.thickness = args.number(8)
        element.contact_gap_tol = args.number(9)
        element.contact_force_tol = args.number(10)
        element.contact_initial = optional_integer(args, n, 11, 0) == 0
    append_element(s, element^)


def wall[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    var spatial = kind in ["MVLEM_3D", "SFI_MVLEM_3D", "E_SFI_MVLEM_3D"]
    var sfi = kind in ["SFI_MVLEM", "E_SFI", "SFI_MVLEM_3D", "E_SFI_MVLEM_3D"]
    var start = 8 if spatial or not sfi else 7
    expect(n >= start, kind + " expects tag, nodes, panel count and geometry options")
    var count = args.integer(start - (1 if spatial else 2))
    expect(count > 0 and (not sfi or count <= 999), kind + " invalid panel count")
    var options: List[String] = ["-width", "-thick"]
    if sfi:
        options.append("-mat")
    else:
        options.append("-rho")
        options.append("-matConcrete")
        options.append("-matSteel")
        options.append("-matShear")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    element.do_rayleigh = True
    if spatial:
        element.wall.c = 0.4
        element.wall3d_thickness_modifier = 0.63
        element.wall3d_poisson = 0.25
        set_element_nodes(s, element, integers(args, 3, 7))
    else:
        var first = 3 if sfi else 4
        set_element_nodes(s, element, integers(args, first, first + 2))
        element.wall.c = args.number(start - 1)
    var offsets: Dict[String, Int] = {}
    var i = start
    while i < n:
        var flag = args.word(i)
        if spatial and flag in ["-CoR", "-ThickMod", "-Poisson", "-Density", "-Eave"]:
            require(i + 1 < n and (sfi or flag != "-Eave"), kind + " option " + flag)
            var value = args.number(i + 1)
            if flag == "-CoR":
                element.wall.c = value
            elif flag == "-ThickMod":
                element.wall3d_thickness_modifier = value
            elif flag == "-Poisson":
                element.wall3d_poisson = value
            elif flag == "-Density":
                element.rho = value
            else:
                element.wall3d_modulus = value
            i += 2
            continue
        require(flag in options, kind + " option " + flag)
        expect(flag not in offsets, kind + " repeated option " + flag)
        var size = 1 if flag == "-matShear" else count
        expect(size < n - i, kind + " incomplete option " + flag)
        offsets[flag] = i + 1
        i += size + 1
    expect(len(offsets) == len(options), kind + " missing panel options")
    if not sfi:
        if not spatial:
            _ = args.number(3)
        element.material = args.integer(offsets["-matShear"])
    for j in range(count):
        var width = args.number(offsets["-width"] + j)
        var thickness = args.number(offsets["-thick"] + j)
        var rho = args.number(offsets["-rho"] + j) if not sfi else 0.0
        var concrete = args.integer(offsets["-mat" if sfi else "-matConcrete"] + j)
        var steel = args.integer(offsets["-matSteel"] + j) if not sfi else -1
        expect(
            width > 0 and thickness > 0 and 0.0 <= rho <= 1.0, kind + " invalid panel properties"
        )
        element.wall.fibers.append(MVLEMFiber(width, thickness, rho, concrete, steel))
    append_element(s, element^)


def hinge_beam[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    if s.dimension == 3:
        spatial_hinge_beam(s, n, args)
        return
    require(s.dimension == 2 and s.dofs == 3, "beamWithHinges model dimension or DOFs")
    var transform_index = 12
    expect(
        n > transform_index, "beamWithHinges expects end sections, lengths, interior and transform"
    )
    var element = ElementInput()
    element.id = args.integer(2)
    set_element_nodes(s, element, integers(args, 3, 5))
    var section = SectionInput()
    var first = args.integer(5)
    var first_length = args.number(6)
    var last = args.integer(7)
    var last_length = args.number(8)
    section.E = args.number(9)
    section.A = args.number(10)
    var transform = args.integer(transform_index)
    expect(transform in s.transforms, "beamWithHinges geomTransf not found")
    apply_beam_transform(s, element, transform)
    var iterations = 10
    var tolerance = 1.0e-10
    var has_density = False
    var i = transform_index + 1
    while i < n:
        var option = args.word(i)
        if option == "-mass":
            expect(i + 1 < n, "beamWithHinges -mass expects a density")
            i += 1
            element.rho = args.number(i)
            has_density = True
        elif not has_density and option != "" and not option.startswith("-"):
            element.rho = args.number(i)
            has_density = True
        elif option == "-iter":
            expect(i + 2 < n, "beamWithHinges -iter expects max_iters tol")
            iterations = args.integer(i + 1)
            tolerance = args.number(i + 2)
            i += 2
        else:
            require(False, "beamWithHinges option " + option)
        i += 1
    section.type = "HingeRadauSection2d"
    section.I = args.number(11)
    section.hinge_radau.section_i = first
    section.hinge_radau.section_j = last
    section.hinge_radau.length_i = first_length
    section.hinge_radau.length_j = last_length
    section.hinge_radau.max_iters = iterations
    section.hinge_radau.tolerance = tolerance
    element.type = "forceBeamColumn2d"
    element.do_rayleigh = True
    element.integration = "HingeRadau"
    element.num_int_pts = 6
    element.section = add_hinge_section(s, section^)
    append_element(s, element^)


def spatial_hinge_beam[A: CommandArgs](mut builder: CaseBuilder, count: Int, words: A) raises:
    expect(
        builder.dofs == 6 and count >= 16,
        "3D beamWithHinges requires end sections, hinge lengths and interior properties",
    )
    var first = words.integer(5)
    var last = words.integer(7)
    var length_i = words.number(6)
    var length_j = words.number(8)
    require(length_i >= 0.0 and length_j >= 0.0, "negative hinge length")
    for tag in [first, last]:
        var supported = False
        for section in builder.input.sections:
            if section.id == tag:
                supported = section.type in [
                    "ElasticSection3d",
                    "AggregatorSection3d",
                    "FiberSection3d",
                ]
                break
        require(supported, "3D beamWithHinges requires elastic end sections")
    var interior = SectionInput()
    interior.type = "ElasticSection3d"
    interior.E = words.number(9)
    interior.A = words.number(10)
    interior.Iz = words.number(11)
    interior.Iy = words.number(12)
    interior.G = words.number(13)
    interior.J = words.number(14)
    var transform = words.integer(15)
    require(
        transform in builder.transforms and builder.transforms[transform].kind == "Linear",
        "3D beamWithHinges requires Linear geomTransf",
    )
    var element = ElementInput()
    element.id = words.integer(2)
    element.type = "forceBeamColumn3d"
    element.do_rayleigh = True
    element.integration = "Custom"
    element.num_int_pts = 6
    set_element_nodes(builder, element, [words.integer(3), words.integer(4)])
    apply_beam_transform(builder, element, transform)
    var i = 16
    while i < count:
        var option = words.word(i)
        if option == "-mass":
            expect(i + 1 < count, "beamWithHinges -mass requires density")
            element.rho = words.number(i + 1)
            i += 2
        elif option == "-iter":
            expect(i + 2 < count, "beamWithHinges -iter expects iteration count and tolerance")
            _ = words.integer(i + 1)
            _ = words.number(i + 2)
            i += 3
        else:
            require(False, "3D beamWithHinges option " + option)
    var quadrature = hinge_quadrature(
        builder, element, HingeIntegration("HingeRadau", length_i, length_j)
    )
    var middle = add_generated_elastic_section(builder, interior^)
    element.beam_section_tags = [first, 0, 0, 0, 0, last]
    element.section = add_integrated_beam_section(
        builder,
        [first, middle, middle, middle, middle, last],
        False,
        False,
        quadrature,
        spatial_hinge=True,
    )
    append_element(builder, element^)


def block[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, spatial: Bool, python: Bool) raises:
    var command = "block3D" if spatial else "block2D"
    var base = 4 if spatial else 3
    expect(n >= base + 5, command + " expects subdivisions, tags, element and coordinates")
    var nx = args.integer(1)
    var ny = args.integer(2)
    var nz = args.integer(3) if spatial else 0
    expect(
        nx > 0 and ny > 0 and (not spatial or nz > 0), command + " requires positive subdivisions"
    )
    var first_node = args.integer(base)
    var first_element = args.integer(base + 1)
    var kind = args.word(base + 2)
    var start = base + 3
    var end = n - 1
    var count: Int
    if spatial:
        if python and kind == "SSPBrick":
            kind = "SSPbrick"
        require(s.dimension == 3 and s.dofs == 3, command + " requires a 3D solid model")
        require(
            kind in ["stdBrick", "bbarBrick", "SSPbrick"],
            command + " element type " + kind,
        )
        count = 8
    else:
        require(s.dimension in [2, 3], command + " model dimension")
        if kind in ["ASDAbsorbingBoundary2D", "ASDAbsorbingBoundary3D"]:
            absorbing_boundary(s, n, args, kind)
            return
        if kind == "LysmerTriangle":
            lysmer_triangle(s, n, args)
            return
        if kind.upper() in ["PML", "PMLVISCOUS", "PML2D_12", "PML2D_3", "PML2D_5"]:
            pml_element(s, n, args, kind.upper())
            return
        if kind == "mixedQuad":
            kind = "bbarQuad"
        elif kind in ["shell", "Shell", "shellMITC4", "ShellMITC4"]:
            kind = "shell"
        elif python and kind == "SSPQuad":
            kind = "SSPquad"
        elif python and kind in ["shellDKGQ", "shellNLDKGQ"]:
            kind = "S" + String(kind[byte=1:])
        require(
            kind
            in [
                "quad",
                "stdQuad",
                "shell",
                "ShellDKGQ",
                "ShellNLDKGQ",
                "bbarQuad",
                "enhancedQuad",
                "SSPquad",
                "quad8n",
                "quad9n",
                "quad3d",
            ],
            command + " element type " + kind,
        )
        count = 8 if kind == "quad8n" else 9 if kind == "quad9n" else 4
        if not python and end - start >= 2 and args.token(end - 2) == "-numEleNodes":
            var requested = args.integer(end - 1)
            require(requested in [4, count], command + " incompatible -numEleNodes")
            end -= 2
    expect(end > start, command + " missing element properties")
    var options = args.copy()
    var coordinate_start = 0
    if python:
        var property_count = 1
        if not spatial:
            require(
                kind
                in [
                    "quad",
                    "stdQuad",
                    "enhancedQuad",
                    "SSPquad",
                    "bbarQuad",
                    "shell",
                    "ShellDKGQ",
                    "ShellNLDKGQ",
                ],
                command + " element type " + kind,
            )
            if kind in ["quad", "stdQuad", "enhancedQuad", "SSPquad"]:
                property_count = 3
            elif kind == "bbarQuad":
                property_count = 2
        end = start + property_count
        coordinate_start = end
        if not spatial and args.token(end) == "-numEleNodes":
            require(args.integer(end + 1) == 4, command + " incompatible -numEleNodes")
            coordinate_start += 2
    elif end - start == 1:
        var unpacked = args.list_or_scalar(start)
        options = unpacked^
        start = 0
        end = options.count()
    var element = ElementInput()
    element.type = "fourNodeQuad" if kind in ["quad", "stdQuad"] else kind
    if kind in ["shell", "ShellDKGQ", "ShellNLDKGQ"]:
        require(
            s.dimension == 3 and s.dofs == 6 and end - start == 1, command + " shell section form"
        )
        element.section = options.integer(start)
    else:
        if continuum_nodes(kind) > 0:
            var dimension = continuum_dimension(kind)
            require(
                s.dimension == dimension and s.dofs == dimension,
                command + " model dimension or DOFs",
            )
        solid_properties(element, end, options, kind, start)
    var row = s.dimension + 1
    var coordinates = args.copy() if python else args.list(n - 1)
    var coordinate_count = coordinates.count() - coordinate_start
    if python:
        var corners = 8 if spatial else 4
        expect(coordinate_count >= corners * row, command + " missing corner coordinates")
    else:
        expect(coordinate_count % row == 0, command + " incomplete coordinate row")
    var max_points = 27 if spatial else 9
    var points: Dict[Int, List[Float64]] = {}
    var order: List[Int] = []
    var point_count = coordinate_count // row
    if python:
        point_count = min(point_count, max_points)
    for index in range(point_count):
        var i = coordinate_start + index * row
        var point = coordinates.integer(i) - 1
        expect(0 <= point < max_points, command + " invalid geometry node tag")
        if point not in points:
            order.append(point)
        points[point] = doubles(coordinates, i + 1, i + row)
    # OPS_doBlock2D halves the element loop when nine geometry rows were read.
    var element_divisor = 2 if python and not spatial and point_count == 9 else 1
    add_block(
        s, element, points^, order, (nx, ny, nz), first_node, first_element, count, element_divisor
    )


def brick_up[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    var count = 20 if kind == "20_8_BrickUP" else 8
    var start = 3 + count
    var end = start + 6
    require(n >= end, kind + " arguments")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    var nodes = integers(args, 3, start)
    set_element_nodes(s, element, nodes)
    if count == 8:
        element.solid_extra_nodes = None
        for i in range(4, count):
            element.extra_nodes[i - 4] = nodes[i]
    element.material = args.integer(start)
    element.up_bulk = args.number(start + 1)
    element.quad_density = args.number(start + 2)
    element.up_perm_x = args.number(start + 3)
    element.up_perm_y = args.number(start + 4)
    element.up_perm_z = args.number(start + 5)
    var body = StaticTuple[Float64, 3](fill=0.0)
    var axis = 0
    for i in range(end, n):
        if args.token(i) == "-lumped":
            require(count == 8, kind + " lumped mass")
            element.up_lumped_mass = True
        else:
            require(axis < 3, kind + " body acceleration form")
            body[axis] = args.number(i)
            axis += 1
    element.quad_body_x = body[0]
    element.quad_body_y = body[1]
    element.up_body_z = body[2]
    append_element(s, element^)


def timoshenko_beam[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    var spatial = s.dimension == 3
    require(s.dimension in [2, 3] and n >= 7, "ElasticTimoshenkoBeam argument form")
    var suffix = "3d" if spatial else "2d"
    var section_type = "ElasticSection" + suffix
    var start = 5
    while start < n and args.token(start) not in ["-mass", "-cMass", "-geomNonlinear"]:
        start += 1
    var section = SectionInput()
    section.type = section_type
    if start == 7:
        var section_tag = args.integer(5)
        var found = False
        for candidate in s.input.sections:
            if candidate.id == section_tag:
                require(candidate.type == section_type, "ElasticTimoshenkoBeam section type")
                section = candidate.copy()
                found = True
                break
        expect(found, "ElasticTimoshenkoBeam section not found")
        if section.G == 0.0:
            section.G = 1.0
        if section.shear_rigidity_y == 0.0:
            section.shear_rigidity_y = section.G * section.A
        if spatial and section.shear_rigidity_z == 0.0:
            section.shear_rigidity_z = section.G * section.A
    else:
        require(start == (14 if spatial else 11), "ElasticTimoshenkoBeam property form")
        section.E = args.number(5)
        section.G = args.number(6)
        section.A = args.number(7)
        if spatial:
            section.J = args.number(8)
            section.Iy = args.number(9)
            section.Iz = args.number(10)
            section.shear_rigidity_y = section.G * args.number(11)
            section.shear_rigidity_z = section.G * args.number(12)
        else:
            section.I = args.number(8)
            section.shear_rigidity_y = section.G * args.number(9)
    var element = ElementInput()
    element.type = "elasticBeamColumn" + suffix
    element.id = args.integer(2)
    set_element_nodes(s, element, integers(args, 3, 5))
    apply_beam_transform(s, element, args.integer(start - 1))
    section.timoshenko = True
    while start < n:
        var option = args.word(start)
        if option == "-geomNonlinear":
            section.timoshenko_geom_nonlinear = True
        elif option == "-mass":
            expect(start + 1 < n, "ElasticTimoshenkoBeam -mass expects a value")
            start += 1
            element.rho = args.number(start)
        elif option == "-cMass":
            element.use_cmass = True
        else:
            require(False, "ElasticTimoshenkoBeam option " + option)
        start += 1
    element.section = add_hinge_section(s, section^)
    append_element(s, element^)


def pfem_triangle[A: CommandArgs](mut s: CaseBuilder, args: A, kind: String, python: Bool) raises:
    if s.dimension == 3 and python and kind == "PFEMElementBubble":
        pfem_spatial_bubble(s, args)
        return
    require(s.dimension == 2 and s.dofs == 2, kind + " requires planar PFEM nodes")
    if python:
        require(
            kind in ["PFEMElementBubble", "MINI", "PFEMElementCompressible"], kind + " Tcl spelling"
        )
    else:
        require(
            kind in ["PFEMElement2D", "PFEMElement2DBuble", "PFEMElement2DMini"],
            kind + " OpenSeesPy spelling",
        )
    var mode = PFEMTriangleKind.Fluid
    if kind in ["PFEMElement2DBuble", "PFEMElementBubble"]:
        mode = PFEMTriangleKind.Bubble
    elif kind in ["PFEMElement2DMini", "MINI"]:
        mode = PFEMTriangleKind.Mini
    elif kind == "PFEMElementCompressible":
        mode = PFEMTriangleKind.Compressible
    var has_bubble_node = mode in [PFEMTriangleKind.Mini, PFEMTriangleKind.Compressible]
    var start = 7 if has_bubble_node else 6
    var n = args.count()
    expect(
        start + 4 <= n <= start + (7 if mode == PFEMTriangleKind.Fluid else 6),
        kind
        + " expects density, viscosity, body acceleration and optional thickness and bulk modulus",
    )
    var nodes: List[Int] = []
    var x = 0.0
    var y = 0.0
    for i in range(3):
        var tag = args.integer(3 + i)
        expect(tag in s.nodes and s.nodes[tag].ndf == 2, kind + " velocity node")
        if tag not in s.elements_state.pressure_nodes and mode == PFEMTriangleKind.Fluid:
            # The pinned legacy constructor resolves its integer argument as node tag 1.
            expect(
                tag != 1 and 1 in s.nodes and s.nodes[1].ndf == 1,
                "PFEMElement2D requires pressure node 1",
            )
            s.elements_state.pressure_nodes[tag] = 1
        expect(
            tag in s.elements_state.pressure_nodes,
            kind + " has no pressure constraint for node " + String(tag),
        )
        nodes.append(tag)
        nodes.append(s.elements_state.pressure_nodes[tag])
        x += s.nodes[tag].x
        y += s.nodes[tag].y
    if has_bubble_node:
        var tag = args.integer(6)
        expect(tag not in s.nodes, kind + " bubble node already exists")
        add_node(s, tag, [x / 3.0, y / 3.0], 2)
        nodes.append(tag)
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "PFEMElement2D"
    if mode == PFEMTriangleKind.Bubble:
        element.type = "PFEMElement2DBubble"
    elif mode == PFEMTriangleKind.Mini:
        element.type = "PFEMElement2Dmini"
    elif mode == PFEMTriangleKind.Compressible:
        element.type = "PFEMElement2DCompressible"
    set_element_nodes(s, element, nodes)
    var properties = PFEMTriangleProperties(
        mode,
        args.number(start),
        args.number(start + 1),
        args.number(start + 2),
        args.number(start + 3),
        optional_number(args, n, start + 4, 1.0),
        optional_number(
            args, n, start + 5, 2150000000.0 if mode == PFEMTriangleKind.Compressible else -1.0
        ),
        optional_number(args, n, start + 6, 1.0) != 0.0,
        0.0,
    )
    expect(
        properties.density > 0.0 and properties.viscosity >= 0.0 and properties.thickness > 0.0,
        kind + " fluid properties",
    )
    expect(mode != PFEMTriangleKind.Compressible or properties.bulk > 0.0, kind + " bulk modulus")
    element.pfem = properties^
    element.exclude_frame_rayleigh = True
    append_element(s, element^)


def pfem_spatial_bubble[A: CommandArgs](mut s: CaseBuilder, args: A) raises:
    require(s.dimension == 3 and s.dofs == 3, "spatial PFEM bubble requires three velocity DOFs")
    var n = args.count()
    expect(
        n in [12, 13],
        "spatial PFEM bubble expects four nodes, rho, mu, bx, by, bz and optional bulk",
    )
    var nodes: List[Int] = []
    for i in range(3, 7):
        var tag = args.integer(i)
        expect(tag in s.nodes and s.nodes[tag].ndf == 3, "spatial PFEM velocity node")
        expect(
            tag in s.elements_state.pressure_nodes,
            "spatial PFEM bubble requires pressure constraints",
        )
        nodes.append(tag)
        nodes.append(s.elements_state.pressure_nodes[tag])
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "PFEMElement3DBubble"
    set_element_nodes(s, element, nodes)
    var properties = PFEMTriangleProperties(
        PFEMTriangleKind.SpatialBubble,
        args.number(7),
        args.number(8),
        args.number(9),
        args.number(10),
        1.0,
        optional_number(args, n, 12, -1.0),
        True,
        args.number(11),
    )
    expect(
        properties.density > 0.0 and properties.viscosity >= 0.0, "spatial PFEM fluid properties"
    )
    element.pfem = properties^
    element.exclude_frame_rayleigh = True
    append_element(s, element^)
