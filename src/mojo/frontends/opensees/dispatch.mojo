from .commands.pile_soil_generator import pile_soil_generation
from .commands.pipe_commands import pipe_material, pipe_section
from .commands.sections import define_yield_surface
from engine_api.case_builder import CaseBuilder
from engine_api.builder.sections import append_section_fibers
from engine_api.builder.sections_state import FiberSectionState
from .args import CommandArgs, expect, require
from .host import CommandHost
from .reply import Reply
from .state import CommandState, end_fiber_section
from .commands.backbone import define_backbone
from .commands.limit_state import define_limit_curve
from .commands.analysis import handle as analysis
from .commands.constraints import handle as constraints
from .commands.damping import handle as damping
from .commands.elements import handle as elements, inelastic_ys_beam
from .commands.domain_queries import is_domain_query, domain_query
from .commands.gid import print_gid
from .commands.shallow_foundation import shallow_foundation
from .commands.recorder_files import convert_recorder_file, strip_recorder_xml
from .commands.environment import handle as environment
from .commands.friction import handle as friction
from .commands.loads import handle as loads
from .commands.mass import handle as mass
from .commands.materials import handle as materials
from .commands.oo_rules import define_oo_rule
from .commands.model import handle as model
from sections.tester import is_tester_command
from .commands.nd_materials import handle as nd_materials
from .commands.nodes import handle as nodes
from .commands.node_coordinates import set_node_coordinate
from .commands.parameters import handle as parameters
from .commands.patterns import handle as patterns
from .commands.recorders import handle as recorders
from .commands.sections import handle as sections, add_fiber_args
from .commands.transforms import handle as transforms


def changes_settings(command: String) -> Bool:
    return command in [
        "analysis",
        "constraints",
        "algorithm",
        "integrator",
        "test",
        "system",
        "numberer",
        "wipeAnalysis",
        "modalDamping",
        "modalDampingQ",
        "damping",
        "rayleigh",
        "setElementRayleighDampingFactors",
        "setElementRayleighFactors",
        "region",
        "parameter",
        "updateParameter",
        "addToParameter",
        "setCreep",
        "updateMaterialStage",
        "getNodeTags",
        "nodeBounds",
    ]


def dispatch_builder[
    A: CommandArgs, H: CommandHost
](
    mut builder: CaseBuilder,
    mut state: CommandState,
    command: String,
    args: A,
    host: H,
    registered_as: String = "",
) raises -> Reply:
    if command in ["PySimple1Gen", "TzSimple1Gen"]:
        pile_soil_generation(command, args, host)
        return Reply(clear=True)
    if command == "ShallowFoundationGen":
        expect(
            args.count() == 5 or (host.python_semantics() and args.count() > 5),
            (
                "ShallowFoundationGen expects foundation ID, connecting node, input file and"
                " footing condition"
            ),
        )
        var tag = args.integer(1)
        shallow_foundation(
            tag,
            args.integer(2),
            args.integer(4),
            host.input_path(args.word(3)),
            String(tag) if host.python_semantics() else args.word(1),
        )
        return Reply(clear=True)
    if command == "stripXML":
        expect(args.count() >= 3, "stripXML expects input.xml output.dat and optional output.xml")
        strip_recorder_xml(
            host.input_path(args.word(1)), args.word(2), args.word(3) if args.count() > 3 else ""
        )
        return Reply(clear=True)
    if command == "printGID":
        print_gid(builder, args, host.python_semantics())
        return Reply(clear=True)
    if command in ["convertBinaryToText", "convertTextToBinary"]:
        expect(args.count() >= 3, command + " expects input and output filenames")
        convert_recorder_file(
            host.input_path(args.word(1)), args.word(2), command == "convertBinaryToText"
        )
        return Reply()
    if command == "setNodeCoord":
        return set_node_coordinate(builder, args)
    if command == "updateElementDomain":
        require(
            not len(builder.stale_element_coordinates)
            or (not len(builder.input.stages) and builder.analysis_state.steps == 0),
            "updateElementDomain between solves requires an interactive session",
        )
        builder.stale_element_coordinates.clear()
        return Reply()
    if command == "domainChange":
        # The eventual batch solve always builds its analysis from the staged model.
        return Reply()
    # Hosts can retain a command's registered family across renames.
    var route = command.copy() if registered_as == "" else registered_as.copy()
    if (
        route in ["model", "getNDM", "getNDF", "wipe", "puts", "print"]
        or is_tester_command(route)
        or route == "uniaxialTest"
        or route.endswith("UniaxialTest")
    ):
        return model(builder, state, command, args)
    if command == "remove" and args.token(1) in ["mp", "MPconstraint"]:
        return constraints(builder, command, args, host.python_semantics())
    if route == "mass":
        return mass(builder, command, args, host.python_semantics())
    if route == "node":
        return nodes(builder, command, args)
    if route == "pressureConstraint":
        require(host.python_semantics(), "pressureConstraint requires OpenSeesPy semantics")
        expect(args.count() == 3, "pressureConstraint expects a velocity node and a pressure node")
        var tag = args.integer(1)
        var pressure = args.integer(2)
        expect(
            tag in builder.nodes and pressure in builder.nodes and tag != pressure,
            "pressureConstraint node not found or repeated",
        )
        expect(
            builder.nodes[pressure].ndf == 1 and tag not in builder.elements_state.pressure_nodes,
            "pressureConstraint requires a new constraint and one pressure DOF",
        )
        builder.elements_state.pressure_nodes[tag] = pressure
        return Reply()
    if route == "nodePressure":
        expect(args.count() >= 2, "nodePressure expects a node tag")
        _ = args.integer(1)
        return Reply(0.0)
    if route == "geomTransf":
        return transforms(builder, command, args)
    if route in [
        "fix",
        "fixX",
        "fixY",
        "fixZ",
        "equalDOF",
        "equalDOF_Mixed",
        "equationConstraint",
        "rigidDiaphragm",
        "rigidLink",
    ]:
        return constraints(builder, command, args, host.python_semantics())
    if route == "hystereticBackbone":
        return define_backbone(builder, args)
    if route == "limitCurve":
        return define_limit_curve(builder, args)
    if route == "strengthControl" and host.python_semantics():
        return define_oo_rule(builder, "strengthDegradation", args)
    if route in ["unloadingRule", "stiffnessDegradation", "strengthDegradation"]:
        return define_oo_rule(builder, route, args)
    if route == "uniaxialMaterial":
        if host.python_semantics() and args.token(1) == "Pipe":
            pipe_material(builder, args)
            return Reply()
        return materials(builder, command, args, host.python_semantics())
    if route == "nDMaterial":
        return nd_materials(builder, command, args, host.python_semantics())
    if route in ["plasticMaterial", "ysEvolutionModel", "yieldSurface_BC"]:
        return define_yield_surface(state.section, command, args)
    if route == "section":
        if host.python_semantics() and args.token(1) == "Pipe":
            pipe_section(builder, args)
            return Reply()
        return sections(builder, state.section, args, host)
    if route in ["patch", "layer", "fiber"]:
        expect(
            Bool(state.section.active_tag), command + " is only supported inside a Fiber section"
        )
        var fibers = FiberSectionState()
        add_fiber_args(
            fibers, command, args.count(), args, host.python_semantics() and builder.dimension == 3
        )
        append_section_fibers(builder, state.section.active_tag.value(), fibers)
        return Reply()
    if route == "cyclicModel":
        require(not host.python_semantics(), "cyclicModel requires Tcl")
        expect(args.count() == 3 and args.word(1) == "linear", "cyclicModel linear expects a tag")
        var tag = args.integer(2)
        expect(tag not in state.section.linear_cycles, "duplicate cyclicModel")
        state.section.linear_cycles.add(tag)
        return Reply()
    if route in ["element", "block2D", "block3D"]:
        require(
            not len(builder.stale_element_coordinates),
            "new elements with unsynchronized node coordinates",
        )
    if (
        route == "element"
        and args.count() >= 2
        and args.word(1)
        in [
            "inelastic2dYS01",
            "inelastic2dYS02",
            "inelastic2dYS03",
        ]
    ):
        inelastic_ys_beam(builder, state.section, args, host.python_semantics())
        return Reply()
    if route in ["element", "beamIntegration", "block2D", "block3D", "damageModel"]:
        var reply = elements(builder, command, args, host.python_semantics())
        if command == "element":
            # Some constructors share a solver representation. Preserve the public
            # class for queries, including the positional section form of truss.
            var kind = args.word(1).lower()
            if kind == "modelasticbeam":
                kind = "modelasticbeam3d" if builder.dimension == 3 else "modelasticbeam2d"
            if kind in ["truss", "corottruss"] and args.count() == 6:
                kind += "section"
            if kind in [
                "actuator",
                "corotactuator",
                "trusssection",
                "corottrusssection",
                "modelasticbeam2d",
                "modelasticbeam3d",
                "elastictimoshenkobeam",
                "elasticforcebeamcolumn",
                "forcebeamcolumncbdi",
                "forcebeamcolumncsbdi",
                "elasticforcebeamcolumnwarping",
                "forcebeamcolumnwarping",
                "mixedbeamcolumn",
                "dispbeamcolumnthermal",
                "forcebeamcolumnthermal",
                "truss2",
                "corottruss2",
            ]:
                builder.elements_state.declared_element_types[args.integer(2)] = kind^
        return reply^
    if route == "frictionModel":
        return friction(builder, command, args)
    if route in [
        "pattern",
        "timeSeries",
        "remove",
        "groundMotion",
        "imposedMotion",
        "imposedSupportMotion",
    ]:
        return patterns(builder, state, command, args, host)
    if route in ["load", "eleLoad", "sp"]:
        return loads(builder, state.in_pattern, command, args, host)
    if route in [
        "system",
        "numberer",
        "constraints",
        "algorithm",
        "analysis",
        "test",
        "integrator",
        "analyze",
        "wipeAnalysis",
        "setTime",
        "setCreep",
        "loadConst",
        "nodeDisp",
        "eigen",
        "modalDamping",
        "modalDampingQ",
        "InitialStateAnalysis",
        "initialize",
    ]:
        return analysis(builder, command, args, host)
    if is_domain_query(command):
        return domain_query(builder, command, args, host.python_semantics())
    if route in [
        "updateMaterialStage",
        "updateMaterials",
        "parameter",
        "addToParameter",
        "updateParameter",
        "setParameter",
    ]:
        return parameters(builder, command, args, host.python_semantics())
    if route in [
        "damping",
        "rayleigh",
        "region",
        "setElementRayleighDampingFactors",
        "setElementRayleighFactors",
    ]:
        return damping(builder, command, args)
    if route in ["recorder", "record"]:
        return recorders(builder, command, args, host.python_semantics())
    if route in [
        "getTime",
        "getNodeTags",
        "nodeBounds",
        "exit",
        "display",
        "fill",
        "plane",
        "port",
        "projection",
        "prp",
        "viewWindow",
        "vpn",
        "vrp",
        "vup",
        "reactions",
        "printModel",
        "logFile",
        "database",
    ]:
        return environment(builder, command, args)
    raise Error("unsupported command")
