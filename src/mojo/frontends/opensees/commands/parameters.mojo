from materials.uniaxial.core import UniMaterialDef
from std.math import isfinite
from .stochastic_process import bind_process_parameter, set_process_parameter
from ..reply import Reply
from materials.von_papa_damage import von_papa_parameter
from solver.run_case.input_types import (
    ElementParameterUpdate,
    NDMaterialParameterUpdate,
    NodalLoadInput,
)
from solver.run_case.loader import material_for_testing
from solver.run_case.truss_material_update import truss_material_parameter, update_truss_material
from .nd_materials import handle_soil_parameter
from engine_api.case_builder import CaseBuilder
from engine_api.builder.parameters import (
    add_solid_parameter_target,
    define_permeability_parameter,
    define_sensitivity_solid_parameter,
    define_sensitivity_beam_parameter,
    define_uniaxial_j2_parameter,
    set_uniaxial_j2_parameter,
    uniaxial_j2_parameter,
    set_element_parameter,
    update_material_stage,
    update_element_parameter,
    update_element_parameter_target,
)
from ..args import CommandArgs, element_response_index, expect, require


def is_plain_parameter(builder: CaseBuilder, tag: Int) -> Bool:
    ref state = builder.analysis_state
    return (
        tag in state.parameter_values
        and tag not in state.node_parameters
        and tag not in state.load_parameters
        and tag not in state.solid_parameters
        and tag not in state.permeability_parameters
        and tag not in builder.stochastic.parameters
    )


def define_truss_parameter(mut s: CaseBuilder, tag: Int, id: Int, name: String) raises -> Bool:
    for element in s.input.elements:
        if element.id != id or element.type != "truss":
            continue
        if name == "A":
            add_solid_parameter_target(s, tag, id, "trussArea")
            s.analysis_state.parameter_values[tag] = element.area
            return True
        if element.section >= 0:
            return False
        var definition = element.truss_material_override.value().copy() if element.truss_material_override else material_for_testing(
            s.input.materials, element.material
        )
        var value = truss_material_parameter(definition, name)
        if value:
            add_solid_parameter_target(s, tag, id, "trussMaterial." + name)
            s.analysis_state.parameter_values[tag] = value.value()
            return True
        return False
    return False


def update_truss_parameter(mut s: CaseBuilder, id: Int, property: String, value: Float64) raises:
    require(isfinite(value), "nonfinite truss parameter")
    for i in range(len(s.input.elements)):
        ref element = s.input.elements[i]
        if element.id != id:
            continue
        if property == "trussArea":
            element.area = value
        else:
            var definition = element.truss_material_override.value().copy() if element.truss_material_override else material_for_testing(
                s.input.materials, element.material
            )
            _ = update_truss_material(definition, String(property[byte=14:]), value)
            element.truss_material_override = definition
        break
    update_element_parameter_target(s, id, property, value)


def _nodal_load_offset(s: CaseBuilder, pattern: Int, target: Int, dof: Int) raises -> Int:
    expect(
        target in s.nodes and 1 <= dof <= s.nodes[target].ndf, "invalid nodal load parameter DOF"
    )
    ref queries = s.patterns_state.load_queries[pattern]
    var offset = 0
    var latest = -1
    for node in queries.node_tags:
        if node == target:
            latest = offset + dof - 1
        offset += s.nodes[node].ndf
    expect(latest >= 0, "node does not have a load in the pattern")
    return latest


def _bind_load_parameter[A: CommandArgs](mut s: CaseBuilder, tag: Int, args: A) raises:
    var pattern = args.integer(3)
    var kind = args.word(4)
    var target = args.integer(5)
    var axis = args.token(6)
    expect(
        pattern == s.patterns_state.active_plain_tag, "parameter requires the active Plain pattern"
    )
    if kind == "loadAtNode":
        var latest = _nodal_load_offset(s, pattern, target, Int(axis))
        s.analysis_state.parameter_values[tag] = s.patterns_state.load_queries[pattern].node_data[
            latest
        ]
    elif kind == "elementLoad":
        require(s.dimension == 2, "beamUniform load parameter requires a planar model")
        if axis == "wTrans":
            axis = "wy"
        elif axis == "wAxial":
            axis = "wx"
        require(axis in ["wy", "wx"], "beamUniform load parameter " + axis)
        var found = False
        for load in s.input.element_loads:
            if load.element == target and load.type == "beamUniform":
                s.analysis_state.parameter_values[tag] = load.wy if axis == "wy" else load.wx
                found = True
                break
        expect(found, "element does not have a beamUniform load in the pattern")
    else:
        raise Error("unsupported load pattern parameter " + kind)
    s.analysis_state.load_parameters[tag] = (pattern, target, axis^)


def _update_load_parameter(mut s: CaseBuilder, tag: Int, value: Float64) raises:
    var (pattern, target, axis) = s.analysis_state.load_parameters[tag]
    expect(
        pattern == s.patterns_state.active_plain_tag and isfinite(value),
        "load parameter requires an active Plain pattern and a finite value",
    )
    if axis in ["wy", "wx"]:
        for i in range(len(s.input.element_loads)):
            ref load = s.input.element_loads[i]
            if load.element == target and load.type == "beamUniform":
                if axis == "wy":
                    load.wy = value
                else:
                    load.wx = value
                ref queries = s.patterns_state.load_queries[pattern]
                for j in range(len(queries.element_loads)):
                    if queries.element_loads[j] == (target, 3):
                        var component = 0 if axis == "wy" else 1
                        queries.element_data[queries.element_data_offsets[j] + component] = value
                        break
                return
        raise Error("element load parameter lost its load")
    var dof = Int(axis)
    var latest = _nodal_load_offset(s, pattern, target, dof)
    ref queries = s.patterns_state.load_queries[pattern]
    var delta = value - queries.node_data[latest]
    queries.node_data[latest] = value
    if delta == 0.0:
        return
    for i in range(len(s.input.loads) - 1, -1, -1):
        ref load = s.input.loads[i]
        if load.node == target and load.dof == dof:
            load.value += delta
            return
    s.input.loads.append(NodalLoadInput(target, dof, delta))


def handle[
    A: CommandArgs
](mut s: CaseBuilder, command: String, args: A, python: Bool) raises -> Reply:
    var n = args.count()
    if command == "updateMaterials":
        _ = update_truss_materials(s, args, python)
        return Reply()
    if command == "updateMaterialStage":
        require(n == 5, "updateMaterialStage argument form")
        var material_first = args.word(1) == "-material" and args.word(3) == "-stage"
        require(
            material_first or (args.word(1) == "-stage" and args.word(3) == "-material"),
            "updateMaterialStage flags",
        )
        var first = args.integer(2)
        var second = args.integer(4)
        update_material_stage(
            s, first if material_first else second, second if material_first else first
        )
    elif command == "parameter":
        require(n >= 2, "parameter requires a tag")
        var tag = args.integer(1)
        var exists = (
            tag in s.analysis_state.parameter_values
            or tag in s.analysis_state.permeability_parameters
        )
        if n in [2, 3]:
            var value = args.number(2) if n == 3 else 1.0
            require(not (python and exists), "duplicate parameter")
            if not exists:
                s.analysis_state.parameter_values[tag] = value
            return Reply(tag)
        require(not exists, "duplicate parameter")
        if n == 6 and args.word(2) == "node":
            var node = args.integer(3)
            var kind = args.word(4)
            var dof = args.integer_token(5)
            expect(node in s.nodes, "parameter references an unknown node")
            ref input = s.nodes[node]
            require(kind in ["coord", "disp"], "node parameter " + kind)
            var dimension = input.coordinate_count if kind == "coord" else input.ndf
            expect(1 <= dof <= dimension, "node parameter dimension out of range")
            var value = 0.0
            if kind == "coord":
                value = input.x if dof == 1 else (input.y if dof == 2 else input.z)
            s.analysis_state.parameter_values[tag] = value
            s.analysis_state.node_parameters[tag] = (node, dof, kind^)
            return Reply(tag)
        if n == 7 and args.word(2) == "loadPattern":
            _bind_load_parameter(s, tag, args)
            return Reply(tag)
        if n == 8 and args.word(2) == "loadPattern":
            require(
                args.word(4) in ["timeSeries", "randomProcessDiscretizer"],
                "load pattern parameter expects a time series",
            )
            bind_process_parameter(s, tag, args)
            return Reply(tag)
        if (
            n >= 5
            and args.word(2) == "element"
            and define_truss_parameter(s, tag, args.integer(3), args.token(4))
        ):
            return Reply(tag)
        require(n in [5, 6, 7] and args.word(2) == "element", "parameter argument form")
        if n == 7:
            require(args.word(4) == "section", "parameter section argument form")
            require(
                define_sensitivity_beam_parameter(
                    s,
                    tag,
                    args.integer(3),
                    args.word(6),
                    args.integer(5),
                ),
                "beam section parameter",
            )
            return Reply(tag)
        if n == 5 and define_sensitivity_beam_parameter(s, tag, args.integer(3), args.word(4)):
            return Reply(tag)
        var tagged_material = n == 6 and args.word(4) in ["material", "-material"]
        require(n == 5 or tagged_material, "parameter argument form")
        var name = args.word(n - 1)
        if define_truss_parameter(s, tag, args.integer(3), name):
            return Reply(tag)
        if define_sensitivity_solid_parameter(s, tag, args.integer(3), name, tagged_material):
            return Reply(tag)
        if uniaxial_j2_parameter(name):
            define_uniaxial_j2_parameter(s, tag, args.integer(3), name)
            return Reply(tag)
        require(not tagged_material, "parameter " + name)
        require(
            name
            in [
                "pressureLowerSide",
                "pressureRightSide",
                "pressureUpperSide",
                "pressureLeftSide",
                "b1",
                "b2",
                "hPerm",
                "vPerm",
                "xPerm",
                "yPerm",
                "zPerm",
                "pressure",
                "rho",
                "stage",
                "kr",
                "kappa",
                "xi",
                "Vp",
                "Vs",
            ],
            "parameter " + name,
        )
        define_permeability_parameter(s, tag, args.integer(3), name)
        return Reply(tag)
    elif command == "addToParameter":
        require(n in [5, 6, 7] and args.word(2) == "element", "addToParameter argument form")
        var tag = args.integer(1)
        require(tag in s.analysis_state.parameter_values, "unknown parameter tag")
        if define_truss_parameter(s, tag, args.integer(3), args.token(4)):
            return Reply(tag)
        if n == 7:
            require(args.word(4) == "section", "addToParameter section argument form")
            require(
                define_sensitivity_beam_parameter(
                    s,
                    tag,
                    args.integer(3),
                    args.word(6),
                    args.integer(5),
                ),
                "beam section parameter",
            )
            return Reply(tag)
        if n == 5 and define_sensitivity_beam_parameter(s, tag, args.integer(3), args.word(4)):
            return Reply(tag)
        var tagged_material = n == 6 and args.word(4) in ["material", "-material"]
        require(n == 5 or tagged_material, "addToParameter argument form")
        require(
            define_sensitivity_solid_parameter(
                s, tag, args.integer(3), args.word(n - 1), tagged_material
            ),
            "addToParameter element property",
        )
        return Reply(tag)
    elif command == "updateParameter":
        require(n == 3, "updateParameter argument form")
        var tag = args.integer(1)
        var value = args.number(2)
        if tag in s.stochastic.parameters:
            set_process_parameter(s, tag, value)
        elif tag in s.analysis_state.load_parameters:
            _update_load_parameter(s, tag, value)
        elif tag in s.analysis_state.node_parameters:
            var (node, dof, kind) = s.analysis_state.node_parameters[tag]
            if kind == "coord":
                ref input = s.nodes[node]
                if dof == 1:
                    input.x = value
                elif dof == 2:
                    input.y = value
                else:
                    input.z = value
        elif tag in s.analysis_state.solid_parameters:
            var targets = s.analysis_state.solid_parameters[tag].copy()
            for element, property in targets:
                if property == "trussArea" or property.startswith("trussMaterial."):
                    update_truss_parameter(s, element, property, value)
                elif property.startswith("wideFlange."):
                    update_element_parameter_target(s, element, property, value)
                elif property.startswith("beam."):
                    update_element_parameter_target(
                        s, element, "sensitivityBeam." + String(property[byte=5:]), value
                    )
                else:
                    update_element_parameter_target(
                        s, element, "sensitivitySolid." + property, value
                    )
        elif tag in s.analysis_state.permeability_parameters:
            update_element_parameter(s, tag, value)
        else:
            require(tag in s.analysis_state.parameter_values, "unknown parameter tag")
        s.analysis_state.parameter_values[tag] = value
        return Reply(tag) if python else Reply(clear=True)
    elif command == "setParameter":
        if n >= 6 and von_papa_parameter(args.token(n - 1)):
            require(
                args.word(1) == ("-val" if python else "-value"),
                "VonPapaDamage setParameter value flag",
            )
            var selector = args.word(3)
            var endpoint = n - 1
            var point = -1
            if n >= 8 and args.token(n - 3) in ["material", "fiber", "Fiber"]:
                point = element_response_index(args, n - 2) - 1
                if point < 0:
                    return Reply()
                endpoint -= 2
            var value = args.number(2)
            var name = args.word(n - 1)
            if selector == "-eleRange":
                require(endpoint == 6, "VonPapaDamage setParameter element range")
                var first = args.integer(4)
                var last = args.integer(5)
                for element in s.input.elements:
                    if min(first, last) <= element.id <= max(first, last):
                        s.analysis_state.nd_material_stages.pending.append(
                            NDMaterialParameterUpdate(element.id, -1, point, name, value)
                        )
            else:
                require(
                    selector in ["-ele", "-eles", "-element"],
                    "VonPapaDamage setParameter element selection",
                )
                for i in range(4, endpoint):
                    s.analysis_state.nd_material_stages.pending.append(
                        NDMaterialParameterUpdate(args.integer(i), -1, point, name, value)
                    )
            return Reply()
        var status = handle_soil_parameter(s, n, args)
        if status:
            return Reply() if python else status.take()
        require(n >= 6 and args.word(1) == "-value", "setParameter argument form")
        var name = args.word(n - 1)
        if uniaxial_j2_parameter(name):
            require(
                n >= 7
                and args.word(3) in ["-ele", "-element"]
                and args.word(n - 2) in ["material", "-material"],
                "setParameter uniaxial J2 argument form",
            )
            var value = args.number(2)
            for i in range(4, n - 2):
                set_uniaxial_j2_parameter(s, args.integer(i), name, value)
            return Reply(0)
        require(
            name in ["xPerm", "yPerm", "zPerm", "friction", "stage", "kr", "kappa", "xi"],
            "setParameter " + name,
        )
        var selection = args.word(3)
        var ids: List[Int] = []
        if selection == "-eleRange":
            require(n == 7, "setParameter range form")
            var first = args.integer(4)
            var last = args.integer(5)
            for element in s.input.elements:
                if first <= element.id <= last:
                    ids.append(element.id)
        else:
            require(selection in ["-ele", "-element"], "setParameter element selection")
            for i in range(4, n - 1):
                var tag = args.integer(i)
                if tag not in ids:
                    ids.append(tag)
        sort(ids)
        set_element_parameter(s, ids, name, args.number(2))
        return Reply(0)
    return Reply()


def update_truss_materials[
    A: CommandArgs
](mut s: CaseBuilder, args: A, python: Bool, opened: Bool = False) raises -> List[
    ElementParameterUpdate
]:
    var n = args.count()
    require(
        not python and n in [5, 7] and args.word(1) == "-material",
        "updateMaterials argument form",
    )
    _ = args.integer(2)
    var name = args.word(3)
    require(
        name in ["E", "Epos", "Eneg", "eta", "sigmaY", "fy", "Fy", "b"],
        "updateMaterials property " + name,
    )
    var updates: List[ElementParameterUpdate] = []
    if n == 7:
        require(args.word(5) == "-parameter", "updateMaterials parameter flag")
        var tag = args.integer(6)
        expect(
            tag not in s.analysis_state.parameter_values
            and tag not in s.analysis_state.permeability_parameters,
            "updateMaterials duplicate parameter tag",
        )

    var integer_value = False
    try:
        _ = args.integer(4)
        integer_value = True
    except:
        pass
    var value = args.number(4)
    require(isfinite(value), "updateMaterials nonfinite value")

    var candidates: List[Tuple[Int, UniMaterialDef]] = []
    var initial_definitions = Dict[Int, UniMaterialDef]()
    var last_accepted = Optional[Int]()
    for i in range(len(s.input.elements)):
        ref element = s.input.elements[i]
        if element.id in s.analysis_state.removed_elements:
            continue
        require(
            element.type in ["truss", "corotTruss"] and element.section < 0,
            "updateMaterials outside direct trusses",
        )
        var definition: UniMaterialDef
        if element.id in s.analysis_state.truss_material_parameters:
            definition = s.analysis_state.truss_material_parameters[element.id]
        elif element.truss_material_override:
            definition = element.truss_material_override.value()
        else:
            if element.material not in initial_definitions:
                initial_definitions[element.material] = material_for_testing(
                    s.input.materials, element.material
                )
            definition = initial_definitions[element.material]
        var previous = truss_material_parameter(definition, name)
        if previous:
            candidates.append((i, definition))
            # Parameter::update(int) leaves the double slot at the value
            # supplied by the last accepting element's setParameter call.
            if integer_value and (not last_accepted or element.id > last_accepted.value()):
                last_accepted = element.id
                value = previous.value()
    for i, source in candidates:
        ref element = s.input.elements[i]
        var definition = source
        _ = update_truss_material(definition, name, value)
        if opened or s.analysis_state.steps == 0:
            element.truss_material_override = definition
            if opened:
                updates.append(ElementParameterUpdate(element.id, name, value))
        else:
            s.analysis_state.truss_material_parameters[element.id] = definition
            s.analysis_state.quad_up_parameter_updates.append(
                ElementParameterUpdate(element.id, "trussMaterial." + name, value)
            )
    return updates^
