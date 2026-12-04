from std.math import sqrt
from elements.beam_integration import beam_integration_is_supported, beam_integration_rule
from engine_api.case_builder import CaseBuilder
from solver.run_case.loader import (
    _mp_constraint_dof,
    _mp_constraint_rigid_constrained_dof,
)
from solver.run_case.input_types import ElementInput, NodalLoadInput
from ..args import CommandArgs, expect
from ..reply import Reply
from .element_classes import element_class_key, element_class_catalog


def is_domain_query(command: String) -> Bool:
    return command in [
        "nodeCoord",
        "nodeMass",
        "getNodeTags",
        "getEleTags",
        "getEleClassTags",
        "eleType",
        "getNumElements",
        "eleNodes",
        "getNodeLoadTags",
        "getNodeLoadData",
        "getEleLoadTags",
        "getEleLoadClassTags",
        "getEleLoadData",
        "getParamTags",
        "getParamValue",
        "sectionLocation",
        "sectionWeight",
        "sectionTag",
        "getCrdTransfTags",
        "getFixedNodes",
        "getFixedDOFs",
        "getConstrainedNodes",
        "getConstrainedDOFs",
        "getRetainedNodes",
        "getRetainedDOFs",
        "getPatterns",
        "getLoadFactor",
    ]


def element_nodes(element: ElementInput) -> List[Int]:
    var nodes: List[Int] = [element.node_1, element.node_2, element.node_3, element.node_4]
    nodes.resize(min(element.node_count, 4), 0)
    if element.solid_extra_nodes:
        nodes.extend(element.solid_extra_nodes.value().copy())
    else:
        for i in range(element.node_count - 4):
            nodes.append(element.extra_nodes[i])
    return nodes^


def external_nodes(builder: CaseBuilder, tag: Int) -> List[Int]:
    for element in builder.input.elements:
        if element.id == tag and tag not in builder.analysis_state.removed_elements:
            var nodes = element_nodes(element)
            if element.type in ["MVLEM_3D", "SFI_MVLEM_3D", "E_SFI_MVLEM_3D"]:
                # The OpenSees wall constructors store the last two external tags in reverse.
                var third = nodes[2]
                nodes[2] = nodes[3]
                nodes[3] = third
            if element.type == "SFI_MVLEM_3D":
                for panel in range(len(element.wall.fibers)):
                    nodes.append(-(element.id * 1000 + panel + 1))
            return nodes^
    return []


def _sp_tags(mut result: List[Int], constraints: List[NodalLoadInput], all_nodes: Bool, tag: Int):
    for sp in constraints:
        if all_nodes or sp.node == tag:
            result.append(sp.node if all_nodes else sp.dof)


def domain_query[
    A: CommandArgs
](builder: CaseBuilder, command: String, args: A, python: Bool) raises -> Reply:
    var result = List[Int]()
    var unique = False
    var ordered = False
    var n = args.count()
    if command in ["eleNodes", "getFixedDOFs", "getConstrainedDOFs", "getRetainedDOFs"]:
        expect(n >= 2, command + " expects a tag")
    if command == "getLoadFactor":
        expect(n >= 2, "getLoadFactor expects a pattern tag")
        var tag = args.integer(1)
        ref patterns = builder.patterns_state
        expect(tag in patterns.pattern_tags, "load pattern not found")
        if tag in patterns.excitation_series:
            ref series = patterns.series[patterns.excitation_series[tag]]
            var time = builder.analysis_state.current_time
            return Reply(
                patterns.excitation_factors[tag] * series.factor_at(time) if time >= 0.0 else 0.0
            )
        if tag in patterns.load_queries:
            return Reply(patterns.load_queries[tag].applied_factor)
        return Reply(Float64(0.0))
    if command in ["sectionLocation", "sectionWeight", "sectionTag"]:
        var tag = args.integer(1)
        var station = args.integer(2) if n > 2 else 0
        expect(
            tag in builder.elements_state.element_tags
            and tag not in builder.analysis_state.removed_elements,
            "unknown element",
        )
        for element in builder.input.elements:
            if element.id != tag:
                continue
            if element.sensitivity_beam_section >= 0 or element.type not in [
                "forceBeamColumn2d",
                "forceBeamColumn3d",
                "dispBeamColumn2d",
                "dispBeamColumn3d",
                "timoshenkoBeamColumn2d",
                "timoshenkoBeamColumn3d",
                "dispBeamColumnNL2d",
                "dispBeamColumnNL3d",
                "elasticForceBeamColumnWarping",
                "forceBeamColumnWarping",
            ]:
                return Reply()
            var count = element.num_int_pts
            var single = 1 <= station <= count
            var tags = List[Int](length=count, fill=element.section)
            var xis = List[Float64]()
            var weights = List[Float64]()
            for section in builder.input.sections:
                if section.id == element.section:
                    if section.mixed_point_count > 0:
                        for i in range(count):
                            tags[i] = section.mixed_sections[i]
                    elif tag in builder.elements_state.uniform_beam_sections:
                        for i in range(count):
                            tags[i] = builder.elements_state.uniform_beam_sections[tag]
                    for i in range(section.mixed_quadrature.count):
                        xis.append(section.mixed_quadrature.locations[i])
                        weights.append(section.mixed_quadrature.weights[i])
                    break
            if command == "sectionTag":
                if python:
                    if single:
                        return Reply(tags[station - 1])
                    return Reply(tags^)
                var formatted = String()
                for i in range(count):
                    if not single or i == station - 1:
                        formatted += String(tags[i]) + " "
                return Reply(formatted^)
            if not len(xis):
                expect(
                    beam_integration_is_supported(element.integration, count),
                    "unsupported integration rule",
                )
                beam_integration_rule(element.integration, count, xis, weights)
            ref a = builder.nodes[element.node_1]
            ref b = builder.nodes[element.node_2]
            var length = sqrt((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2)
            var values = weights^ if command == "sectionWeight" else xis^
            for i in range(count):
                values[i] *= length
            if single:
                if python:
                    return Reply(values[station - 1])
                return Reply(List[Float64](length=1, fill=values[station - 1]))
            return Reply(values^)
        return Reply()
    if command in ["nodeCoord", "nodeMass"]:
        expect(n >= 2, command + " expects a node tag")
        var tag = args.integer(1)
        expect(
            tag in builder.nodes and tag not in builder.analysis_state.removed_nodes, "unknown node"
        )
        ref node = builder.nodes[tag]
        var values: List[Float64] = []
        var component = 0
        if command == "nodeCoord":
            values = [node.x, node.y, node.z]
            values.resize(node.coordinate_count, 0.0)
            if n > 2:
                var axis = args.token(2).lower()
                if axis == "x":
                    component = 1
                elif axis == "y":
                    component = 2
                elif axis == "z":
                    component = 3
                else:
                    expect(python or axis in ["1", "2", "3"], "invalid nodeCoord axis")
                    component = args.integer(2)
                expect(component >= 0, "invalid nodeCoord axis")
        else:
            values.resize(node.ndf, 0.0)
            for i in range(node.ndf):
                var key = (tag, i + 1)
                if key in builder.mass_indices:
                    values[i] = builder.input.masses[builder.mass_indices[key]].value
            if (python and n >= 3) or n == 3:
                component = args.integer(2)
                expect(python or component == -1 or component >= 1, "invalid nodeMass DOF")
        expect(component <= len(values), command + " component out of range")
        if component > 0:
            return Reply(values[component - 1])
        return Reply(values^)
    if command in ["eleType", "getEleClassTags"]:
        expect(n >= 2 if command == "eleType" else n <= 2, "invalid element query arguments")
        var by_tag = Dict[Int, Int]()
        var catalog = element_class_catalog()
        var single = n > 1
        var tag = args.integer(1) if single else 0
        for element in builder.input.elements:
            if (
                single and element.id != tag
            ) or element.id in builder.analysis_state.removed_elements:
                continue
            var key = element_class_key(builder, element)
            expect(key in catalog, "unknown OpenSees class for " + key)
            ref identity = catalog[key]
            if command == "eleType":
                return Reply(identity[0].copy())
            by_tag[element.id] = identity[1]
        expect(not single or tag in by_tag, "unknown element")
        var tags = List[Int]()
        for id in by_tag.keys():
            tags.append(id)
        sort(tags)
        for id in tags:
            result.append(by_tag[id])
    elif command == "getNumElements":
        var count = 0
        for element in builder.input.elements:
            if element.id not in builder.analysis_state.removed_elements:
                count += 1
        result.append(count)
    elif command == "eleNodes":
        result = external_nodes(builder, args.integer(1))
        expect(python or len(result) > 0, "unknown element")
    elif command == "getNodeTags":
        for tag in builder.nodes.keys():
            if tag not in builder.analysis_state.removed_nodes:
                result.append(tag)
        ordered = True
    elif command == "getEleTags":
        for element in builder.input.elements:
            if element.id not in builder.analysis_state.removed_elements:
                result.append(element.id)
        ordered = True
    elif command == "getParamValue":
        expect(n >= 2, "getParamValue requires a parameter tag")
        var tag = args.integer(1)
        expect(tag in builder.analysis_state.parameter_values, "parameter has no defined value")
        return Reply(builder.analysis_state.parameter_values[tag])
    elif command == "getParamTags":
        for tag in builder.analysis_state.parameter_values.keys():
            result.append(tag)
        unique = True
        for tag in builder.analysis_state.permeability_parameters.keys():
            result.append(tag)
        ordered = True
    elif command in [
        "getNodeLoadTags",
        "getNodeLoadData",
        "getEleLoadTags",
        "getEleLoadClassTags",
        "getEleLoadData",
    ]:
        expect(n <= 2, command + " expects at most one pattern tag")
        var tags = builder.patterns_state.pattern_tags.copy()
        if n == 2:
            var tag = args.integer(1)
            expect(tag in tags, "load pattern not found")
            tags = [tag]
        else:
            sort(tags)
        var values = List[Float64]()
        for tag in tags:
            if tag not in builder.patterns_state.load_queries:
                continue
            ref rows = builder.patterns_state.load_queries[tag]
            if command == "getNodeLoadTags":
                result.extend(rows.node_tags.copy())
            elif command == "getNodeLoadData":
                values.extend(rows.node_data.copy())
            elif command == "getEleLoadData":
                values.extend(rows.element_data.copy())
            else:
                for load in rows.element_loads:
                    result.append(load[1] if command == "getEleLoadClassTags" else load[0])
        if command in ["getNodeLoadData", "getEleLoadData"]:
            return Reply(values^)
    elif command == "getCrdTransfTags":
        for tag in builder.transforms.keys():
            result.append(tag)
        ordered = True
    elif command == "getPatterns":
        result = builder.patterns_state.pattern_tags.copy()
        ordered = True
    elif command in ["getFixedNodes", "getFixedDOFs"]:
        var all_nodes = command == "getFixedNodes"
        var tag = 0 if all_nodes else args.integer(1)
        for id in builder.nodes.keys():
            ref node = builder.nodes[id]
            if all_nodes:
                if node.constraint_count > 0:
                    result.append(id)
            elif id == tag:
                for i in range(node.constraint_count):
                    result.append(node.constraint_dof(i))
        for i in range(len(builder.patterns_state.earlier_plain)):
            ref earlier = builder.patterns_state.earlier_plain[i]
            _sp_tags(result, earlier.pattern.sp_constraints, all_nodes, tag)
        _sp_tags(result, builder.input.pattern.sp_constraints, all_nodes, tag)
        for motion in builder.patterns_state.imposed_motions:
            if all_nodes or motion.node == tag:
                result.append(motion.node if all_nodes else motion.dof)
        unique = all_nodes or not python
    else:
        var all_nodes = command.endswith("Nodes")
        var want_retained = command.startswith("getRetained")
        var first = 0 if all_nodes else args.integer(1)
        var second_index = 1 if all_nodes else 2
        var other = args.integer(second_index) if n > second_index else 0
        var filter_dof = args.integer(3) if not all_nodes and n > 3 else 0
        for constraint in builder.input.mp_constraints:
            var node = constraint.retained_node if want_retained else constraint.constrained_node
            var counterpart = (
                constraint.constrained_node if want_retained else constraint.retained_node
            )
            if (not all_nodes and node != first) or (n > second_index and counterpart != other):
                continue
            if all_nodes:
                result.append(node)
                continue
            # Rigid links split matrix rows internally. Public DOF IDs are the
            # paired constrained and retained components, independent of matrix entries.
            var rigid = constraint.type == "rigidDiaphragm"
            var count = constraint.rigid_constrained_dof_count if rigid else constraint.dof_count
            for i in range(count):
                var dof = _mp_constraint_rigid_constrained_dof(
                    constraint, i
                ) if rigid else _mp_constraint_dof(constraint, i)
                if constraint.type == "equalDOF_Mixed":
                    var retained = constraint.retained_dofs[i]
                    var counterpart_dof = dof if want_retained else retained
                    if n <= 3 or counterpart_dof == filter_dof:
                        result.append(retained if want_retained else dof)
                elif n <= 3 or dof == filter_dof:
                    result.append(dof)
        unique = all_nodes or not python
    if unique or ordered:
        sort(result)
    if unique:
        var count = 0
        for i in range(len(result)):
            if count == 0 or result[i] != result[count - 1]:
                result[count] = result[i]
                count += 1
        result.resize(count, 0)
    return tag_reply(result^, python)


def tag_reply(var result: List[Int], python: Bool) -> Reply:
    if python:
        return Reply(result^)
    var formatted = String()
    for value in result:
        formatted += String(value) + " "
    return Reply(formatted^)
