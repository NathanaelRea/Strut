from engine_api.case_builder import CaseBuilder
from frontends.tcl.arguments import Raw, Words, expect, require, word, integer, number, result
from engine_api.builder.loads import add_element_load, add_load, add_sp
from solver.run_case.input_types import ElementLoadInput, element_load_type_tag
from frontends.tcl.arguments import doubles, integers, optional_number


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if not in_pattern:
        for i in range(1, n):
            require(word(w, i) != "-pattern", command + " outside pattern Plain")
        if command == "load":
            expect(False, "load expects a node inside pattern Plain")
        expect(False, command + " requires a load pattern")
    require(not s.patterns_state.active_support, command + " outside pattern Plain")
    if command == "load":
        expect(n >= 3, "load expects a node and values")
        require(word(w, 2) not in ["-NodalThermal", "-nodalThermal"], "load nodal thermal action")
        var tag = integer(interp, w, 1)
        expect(tag in s.nodes, "load node not found")
        var dofs = s.nodes[tag].ndf
        require(n - 2 >= dofs, "load vector shorter than node ndf")
        if n - 2 > dofs and word(w, 2 + dofs) not in ["-const", "-pattern"]:
            return
        for i in range(dofs):
            add_load(s, tag, i + 1, number(interp, w, 2 + i))
    elif command == "sp":
        expect(n >= 4, "sp expects node dof value")
        require(n == 4, "sp options")
        add_sp(s, integer(interp, w, 1), integer(interp, w, 2), number(interp, w, 3))
    elif command == "eleLoad":
        require(n >= 5 and word(w, 1) == "-ele", "eleLoad form (expected -ele ... -type ...)")
        var i = 2
        while i < n and word(w, i) != "-type":
            i += 1
        require(i + 1 < n and i > 2, "eleLoad element selection or -type form")
        var tags = integers(interp, w, 2, i)
        for tag in tags:
            require(
                tag not in s.elements_state.uniform_elastic_hinges_3d,
                "3D beamWithHinges element load",
            )
        var form = word(w, i + 1)
        var start = i + 2
        var payload: ElementLoadInput
        if form == "-LysmerVelocityLoader":
            # The pinned Tcl dispatcher accepts the spelling without creating a load.
            for tag in tags:
                var lysmer = False
                for element in s.input.elements:
                    lysmer = lysmer or (element.id == tag and element.type == "LysmerTriangle")
                require(lysmer, "LysmerVelocityLoader element type")
            return
        if form == "-beamUniform":
            var count = 2 if s.dimension == 3 else 1
            require(count <= n - start <= count + 1, "beamUniform argument form")
            var wy = number(interp, w, start)
            var wz = number(interp, w, start + 1) if s.dimension == 3 else 0.0
            var wx = optional_number(interp, w, n, start + count, 0.0)
            payload = ElementLoadInput(
                0, "beamUniform", element_load_type_tag("beamUniform"), wy, wz, wx, 0, 0, 0, 0
            )
        elif form == "-beamPoint":
            require(s.dimension in [2, 3], "beamPoint outside 2D or 3D")
            var count = 3 if s.dimension == 3 else 2
            require(count <= n - start <= count + 1, "beamPoint argument form")
            var py = number(interp, w, start)
            var pz = number(interp, w, start + 1) if s.dimension == 3 else 0.0
            var x = number(interp, w, start + count - 1)
            expect(0.0 <= x <= 1.0, "beamPoint x must be in [0, 1]")
            var px = optional_number(interp, w, n, start + count, 0.0)
            payload = ElementLoadInput(
                0, "beamPoint", element_load_type_tag("beamPoint"), 0, 0, 0, py, pz, px, x
            )
        elif form in ["-selfWeight", "-SelfWeight"]:
            require(n - start in [2, 3], "selfWeight argument form")
            var x = number(interp, w, start)
            var y = number(interp, w, start + 1)
            var z = optional_number(interp, w, n, start + 2, 0.0)
            payload = ElementLoadInput(
                0, "selfWeight", element_load_type_tag("selfWeight"), y, z, x, 0, 0, 0, 0
            )
        elif form == "-beamThermal":
            require(s.dimension == 2, "beamThermal outside 2D")
            require(
                n - start in [4, 10, 18],
                "beamThermal expects 2, 5, or 9 temperature/location pairs",
            )
            payload = ElementLoadInput(
                0, "beamThermal", element_load_type_tag("beamThermal"), 0, 0, 0, 0, 0, 0, 0
            )
            var values = doubles(interp, w, start, n)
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
            return
        for tag in tags:
            payload.element = tag
            add_element_load(s, payload)
