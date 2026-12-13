from ..reply import Reply
from ..host import CommandHost
from std.pathlib import Path
from std.ffi import _Global
from sections.thermal_profile2d import ThermalShellHistory
from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, expect, require
from engine_api.builder.patterns import track_element_load
from engine_api.builder.loads import add_element_load, add_load, add_sp
from solver.run_case.input_types import ElementLoadInput, element_load_type_tag
from ..args import doubles, integers, optional_number


def _initial_nodal_load_tag() -> Int:
    return 0


# OpenSeesPy's OPS_NodalLoad retains its counter across wipes.
comptime _python_nodal_load_tag = _Global[
    StorageType=Int, name="StrutPythonNodalLoadTag", init_fn=_initial_nodal_load_tag
]


def read_shell_temperature_history(name: String) raises -> ThermalShellHistory:
    var tokens = Path(name).read_text().split()
    expect(
        len(tokens) >= 10 and len(tokens) % 10 == 0,
        "shellThermal file expects time and nine temperatures",
    )
    var history = ThermalShellHistory()
    for offset in range(0, len(tokens), 10):
        var time = Float64(tokens[offset])
        if len(history.times) > 0:
            expect(
                time > history.times[len(history.times) - 1],
                "shellThermal file times must increase",
            )
        history.times.append(time)
        for j in range(1, 10):
            history.increments.append(Float64(tokens[offset + j]) - 20.0)
    return history^


def handle[
    A: CommandArgs, H: CommandHost
](mut s: CaseBuilder, in_pattern: Bool, command: String, args: A, host: H) raises -> Reply:
    var n = args.count()
    if not in_pattern:
        for i in range(1, n):
            require(args.token(i) != "-pattern", command + " outside pattern Plain")
        if command == "load":
            expect(False, "load expects a node inside pattern Plain")
        expect(False, command + " requires a load pattern")
    require(not s.patterns_state.active_support, command + " outside pattern Plain")
    if command == "load":
        expect(n >= 3, "load expects a node and values")
        require(
            args.token(2) not in ["-NodalThermal", "-nodalThermal"], "load nodal thermal action"
        )
        var tag = args.integer(1)
        expect(tag in s.nodes, "load node not found")
        var dofs = s.nodes[tag].ndf
        require(n - 2 >= dofs, "load vector shorter than node ndf")
        if n - 2 > dofs and not host.python_semantics():
            require(
                args.token(2 + dofs) != "-const",
                "load -const in a Tcl pattern (rejected by OpenSees 3.8.0)",
            )
        if n - 2 > dofs and args.token(2 + dofs) not in ["-const", "-pattern"]:
            return Reply()
        var components = doubles(args, 2, 2 + dofs)
        for i in range(dofs):
            add_load(s, tag, i + 1, components[i])
        ref rows = s.patterns_state.load_queries[s.patterns_state.active_plain_tag]
        rows.node_tags.append(tag)
        if host.python_semantics():
            var counter = _python_nodal_load_tag.get_or_create_ptr()
            rows.nodal_load_tags.append(counter[])
            counter[] += 1
        else:
            rows.nodal_load_tags.append(s.patterns_state.next_nodal_load_tag)
            s.patterns_state.next_nodal_load_tag += 1
        rows.node_data.extend(components^)
    elif command == "sp":
        expect(n >= 4, "sp expects node dof value")
        require(n == 4, "sp options")
        add_sp(s, args.integer(1), args.integer(2), args.number(3))
    elif command == "eleLoad":
        require(n >= 5 and args.word(1) == "-ele", "eleLoad form (expected -ele ... -type ...)")
        var i = 2
        while i < n and args.token(i) != "-type":
            i += 1
        require(i + 1 < n and i > 2, "eleLoad element selection or -type form")
        var tags = integers(args, 2, i)
        var form = args.word(i + 1)
        if form == "beamUniform":
            form = "-beamUniform"
        if form != "-beamUniform":
            for element in s.input.elements:
                if element.pipe and element.id in tags:
                    require(False, "Pipe member load type " + form)
        var start = i + 2
        var payload: ElementLoadInput
        var class_tag: Int
        if form == "-LysmerVelocityLoader":
            # The pinned Tcl dispatcher accepts the spelling without creating a load.
            for tag in tags:
                var lysmer = False
                for element in s.input.elements:
                    lysmer = lysmer or (element.id == tag and element.type == "LysmerTriangle")
                require(lysmer, "LysmerVelocityLoader element type")
            return Reply()
        if form == "-beamUniform":
            class_tag = 5 if s.dimension == 3 else 3
            var count = 2 if s.dimension == 3 else 1
            # Both interpreters construct Beam2dUniformLoad for explicit
            # full-span bounds. A missing b/L defaults to 1.
            var full_span = (
                s.dimension == 2
                and n - start in [3, 4]
                and args.number(start + 2) <= 0.0
                and (n - start == 3 or args.number(start + 3) >= 1.0)
            )
            require(full_span or count <= n - start <= count + 1, "beamUniform argument form")
            var wy = args.number(start)
            var wz = args.number(start + 1) if s.dimension == 3 else 0.0
            var wx = optional_number(args, n, start + count, 0.0)
            payload = ElementLoadInput(
                0, "beamUniform", element_load_type_tag("beamUniform"), wy, wz, wx, 0, 0, 0, 0
            )
        elif form == "-beamPoint":
            class_tag = 6 if s.dimension == 3 else 4
            require(s.dimension in [2, 3], "beamPoint outside 2D or 3D")
            var count = 3 if s.dimension == 3 else 2
            require(count <= n - start <= count + 1, "beamPoint argument form")
            var py = args.number(start)
            var pz = args.number(start + 1) if s.dimension == 3 else 0.0
            var x = args.number(start + count - 1)
            expect(0.0 <= x <= 1.0, "beamPoint x must be in [0, 1]")
            var px = optional_number(args, n, start + count, 0.0)
            payload = ElementLoadInput(
                0, "beamPoint", element_load_type_tag("beamPoint"), 0, 0, 0, py, pz, px, x
            )
        elif form in ["-surfaceLoad", "-SurfaceLoad"]:
            class_tag = 9
            payload = ElementLoadInput(
                0, "surfaceLoader", element_load_type_tag("surfaceLoader"), 0, 0, 1, 0, 0, 0, 0
            )
        elif form == "-BrickW":
            class_tag = 7
            for tag in tags:
                var supported = False
                for element in s.input.elements:
                    if element.id == tag:
                        supported = element.type in [
                            "brickUP",
                            "bbarBrickUP",
                            "20_8_BrickUP",
                            "20NodeBrick",
                        ]
                        break
                require(supported, "BrickW requires a supported brick element")
            payload = ElementLoadInput(
                0, "selfWeight", element_load_type_tag("selfWeight"), 1, 1, 1, 0, 0, 0, 0
            )
        elif form in ["-selfWeight", "-SelfWeight"]:
            class_tag = 10
            require(n - start in [2, 3], "selfWeight argument form")
            var x = args.number(start)
            var y = args.number(start + 1)
            var z = optional_number(args, n, start + 2, 0.0)
            payload = ElementLoadInput(
                0, "selfWeight", element_load_type_tag("selfWeight"), y, z, x, 0, 0, 0, 0
            )
        elif form == "-beamTemp":
            class_tag = 8
            require(s.dimension == 2 and n - start in [1, 2, 4], "beamTemp temperature form")
            for tag in tags:
                var modified = False
                for element in s.input.elements:
                    if element.id == tag and element.type == "elasticBeamColumn2d":
                        for section in s.input.sections:
                            if section.id == element.section:
                                modified = Bool(section.bending_z)
                                break
                        break
                require(modified, "beamTemp requires a planar modified elastic beam")
            var top_i = args.number(start)
            var bottom_i = args.number(start + 1) if n - start > 1 else top_i
            var top_j = args.number(start + 2) if n - start == 4 else top_i
            var bottom_j = args.number(start + 3) if n - start == 4 else bottom_i
            payload = ElementLoadInput(
                0,
                "beamTemp",
                element_load_type_tag("beamTemp"),
                top_i,
                bottom_i,
                top_j,
                bottom_j,
                0,
                0,
                0,
            )
        elif form == "-shellThermal":
            class_tag = 14
            require(s.dimension == 3, "shellThermal requires a 3D model")
            require(start < n, "shellThermal requires a temperature profile")
            payload = ElementLoadInput(
                0, "shellThermal", element_load_type_tag("shellThermal"), 0, 0, 0, 0, 0, 0, 0
            )
            if args.token(start) == "-source":
                expect(n - start == 4, "shellThermal -source expects file zMin zMax")
                require(args.word(start + 1) != "-node", "shellThermal nodal source")
                payload.thermal.count = 2
                payload.thermal.locations[0] = args.number(start + 2)
                payload.thermal.locations[1] = args.number(start + 3)
                require(
                    payload.thermal.locations[0] < payload.thermal.locations[1],
                    "shellThermal locations must increase",
                )
                payload.thermal_history = read_shell_temperature_history(
                    host.input_path(args.word(start + 1))
                )
            else:
                require(
                    n - start in [4, 18], "shellThermal expects 2 or 9 temperature/location pairs"
                )
                payload.thermal.count = (n - start) // 2
                for j in range(payload.thermal.count):
                    payload.thermal.temperatures[j] = args.number(start + 2 * j)
                    payload.thermal.locations[j] = args.number(start + 2 * j + 1)
                    if j > 0:
                        require(
                            payload.thermal.locations[j - 1] < payload.thermal.locations[j],
                            "shellThermal locations must increase",
                        )
            payload.thermal.expand_shell_linear()
        elif form == "-beamThermal":
            class_tag = 13 if s.dimension == 3 else 11
            require(
                (s.dimension == 2 and n - start in [4, 10, 18])
                or (s.dimension == 3 and n - start == 4),
                "beamThermal expects temperature/location pairs or a 3D linear gradient",
            )
            payload = ElementLoadInput(
                0, "beamThermal", element_load_type_tag("beamThermal"), 0, 0, 0, 0, 0, 0, 0
            )
            var values = doubles(args, start, n)
            payload.thermal.count = len(values) // 2
            for j in range(payload.thermal.count):
                payload.thermal.temperatures[j] = values[2 * j]
                payload.thermal.locations[j] = values[2 * j + 1]
                if j > 0:
                    require(
                        values[2 * j - 1] < values[2 * j + 1], "beamThermal locations must increase"
                    )
        else:
            require(False, "eleLoad type " + form)
            return Reply()
        for tag in tags:
            payload.element = tag
            add_element_load(s, payload)
            track_element_load(
                s.patterns_state.load_queries[s.patterns_state.active_plain_tag], class_tag, payload
            )
    return Reply()
