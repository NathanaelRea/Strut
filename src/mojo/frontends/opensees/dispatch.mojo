from engine_api.case_builder import CaseBuilder
from engine_api.builder.sections import append_section_fibers
from engine_api.builder.sections_state import FiberSectionState
from .args import CommandArgs, expect
from .host import CommandHost
from .reply import Reply
from .state import CommandState, end_fiber_section
from .commands.analysis import handle as analysis
from .commands.constraints import handle as constraints
from .commands.damping import handle as damping
from .commands.elements import handle as elements
from .commands.environment import handle as environment
from .commands.friction import handle as friction
from .commands.loads import handle as loads
from .commands.mass import handle as mass
from .commands.materials import handle as materials
from .commands.model import handle as model
from .commands.nd_materials import handle as nd_materials
from .commands.nodes import handle as nodes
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
        "damping",
        "rayleigh",
        "region",
        "parameter",
        "updateParameter",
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
    # Hosts can retain a command's registered family across renames.
    var route = command.copy() if registered_as == "" else registered_as.copy()
    if route in ["model", "getNDM", "wipe", "puts", "print"]:
        return model(builder, state, command, args)
    if route == "mass":
        return mass(builder, command, args)
    if route == "node":
        return nodes(builder, command, args)
    if route == "geomTransf":
        return transforms(builder, command, args)
    if route in ["fix", "fixX", "fixY", "fixZ", "equalDOF", "rigidDiaphragm", "rigidLink"]:
        return constraints(builder, command, args)
    if route == "uniaxialMaterial":
        return materials(builder, command, args)
    if route == "nDMaterial":
        return nd_materials(builder, command, args)
    if route == "section":
        return sections(builder, state.section, args, host)
    if route in ["patch", "layer", "fiber"]:
        expect(
            Bool(state.section.active_tag), command + " is only supported inside a Fiber section"
        )
        var fibers = FiberSectionState()
        add_fiber_args(fibers, command, args.count(), args)
        append_section_fibers(builder, state.section.active_tag.value(), fibers)
        return Reply()
    if route in ["element", "beamIntegration", "block2D", "block3D", "damageModel"]:
        return elements(builder, command, args)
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
        return loads(builder, state.in_pattern, command, args)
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
        "loadConst",
        "nodeDisp",
        "eigen",
        "modalDamping",
        "InitialStateAnalysis",
        "initialize",
    ]:
        return analysis(builder, command, args, host)
    if route in ["updateMaterialStage", "parameter", "updateParameter", "setParameter"]:
        return parameters(builder, command, args)
    if route in ["damping", "rayleigh", "region"]:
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
        "nodeCoord",
        "getEleTags",
        "printModel",
        "logFile",
        "database",
    ]:
        return environment(builder, command, args)
    raise Error("unsupported command")
