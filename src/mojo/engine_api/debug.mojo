from std.memory import bitcast
from solver.run_case.input_types import CaseInput


# This projection records the fields populated by the phase-one batch builder.
# Encode floating-point values as IEEE 754 bits for exact comparisons.
def dump_case_input(input: CaseInput) -> String:
    var out = String("model ") + String(input.model.ndm) + " " + String(input.model.ndf) + "\n"
    for node in input.nodes:
        out += String(
            "node ",
            node.id,
            " ",
            bitcast[DType.uint64](node.x),
            " ",
            bitcast[DType.uint64](node.y),
            " ",
            node.ndf,
            " ",
            node.constraint_count,
            " ",
            node.constraint_1,
            " ",
            node.constraint_2,
            "\n",
        )
    for mat in input.materials:
        out += String("material ", mat.id, " ", mat.type, " ", bitcast[DType.uint64](mat.E), "\n")
        if mat.type == "ElasticPP":
            var definition = mat.direct_uniaxial_def
            out += String(
                "elastic pp ",
                definition.mat_type,
                " ",
                bitcast[DType.uint64](definition.p0),
                " ",
                bitcast[DType.uint64](definition.p1),
                " ",
                bitcast[DType.uint64](definition.p2),
                " ",
                bitcast[DType.uint64](definition.p3),
                "\n",
            )
    for load in input.loads:
        out += String(
            "load ", load.node, " ", load.dof, " ", bitcast[DType.uint64](load.value), "\n"
        )
    for elem in input.elements:
        out += String(
            "element ",
            elem.id,
            " ",
            elem.type_tag,
            " ",
            elem.geom_tag,
            " ",
            elem.node_count,
            " ",
            elem.node_1,
            " ",
            elem.node_2,
            " ",
            bitcast[DType.uint64](elem.area),
            " ",
            elem.material,
            "\n",
        )
    out += String("analysis ", input.analysis.type_tag, " ", input.analysis.constraints_tag, "\n")
    for stage in input.stages:
        var a = stage.analysis
        out += String(
            "stage ",
            a.type_tag,
            " ",
            a.constraints_tag,
            " ",
            a.steps,
            " ",
            a.system_tag,
            " ",
            a.numberer_tag,
            " ",
            a.algorithm_tag,
            " ",
            a.integrator_tag,
            " ",
            bitcast[DType.uint64](a.integrator_step),
            " ",
            a.test_type_tag,
            " ",
            bitcast[DType.uint64](a.tol),
            " ",
            a.max_iters,
            " ",
            stage.pattern.has_pattern,
            " ",
            stage.pattern.time_series,
            "\n",
        )
        for attempt in stage.analysis_solver_chain_pool:
            out += String(
                "attempt ",
                attempt.algorithm_tag,
                " ",
                attempt.test_type_tag,
                " ",
                attempt.max_iters,
                " ",
                bitcast[DType.uint64](attempt.tol),
                "\n",
            )
        for load in stage.loads:
            out += String(
                "stage load ",
                load.node,
                " ",
                load.dof,
                " ",
                bitcast[DType.uint64](load.value),
                "\n",
            )
    for series in input.time_series:
        out += String(
            "series ",
            series.tag,
            " ",
            series.type_tag,
            " ",
            bitcast[DType.uint64](series.factor),
            "\n",
        )
    for rec in input.recorders:
        out += String(
            "recorder ",
            rec.type_tag,
            " ",
            rec.output,
            " ",
            rec.node_offset,
            " ",
            rec.node_count,
            " ",
            rec.element_offset,
            " ",
            rec.element_count,
            " ",
            rec.dof_offset,
            " ",
            rec.dof_count,
            "\n",
        )
    for i in input.recorder_nodes_pool:
        out += String("recorder node ", i, "\n")
    for i in input.recorder_elements_pool:
        out += String("recorder element ", i, "\n")
    for i in input.recorder_dofs_pool:
        out += String("recorder dof ", i, "\n")
    return out
