from std.ffi import c_int, c_ssize_t, external_call
from elements import ForceBeamColumn2dScratch
from materials import uniaxial_revert_trial_all
from sections import (
    fiber_section2d_revert_trial_runtime_all,
    fiber_section3d_revert_trial_runtime_all,
)
from solver.assembly import assemble_global_stiffness_and_internal_native_soa
from solver.assembly.context import ActiveElementLoadState, AssemblyScratch
from solver.assembly.frame3d_scratch import Frame3dAssemblyScratch
from solver.profile import AnalysisProfile
from solver.run_case.analysis.auto_penalty import AutoPenaltyStatistics, auto_penalty_value
from solver.run_case.analysis_context import AnalysisDomain, AnalysisModel
from solver.run_case.input_types import AutoConstraintOptions
from solver.sparse_pattern import ElementScatterMap, SparseAssembler


def prepare_auto_constraints(
    model: AnalysisModel,
    mut domain: AnalysisDomain,
    options: AutoConstraintOptions,
) raises:
    ref assembly = model.assembly
    var group_count = len(assembly.auto_groups)
    if group_count == 0 and not options.verbose:
        return
    var stats = AutoPenaltyStatistics(0.0, 0.0, 0.0, 0)
    var nodal_stiffness = List[Float64](length=assembly.node_count, fill=0.0)
    if not options.user_penalty:
        # Capture element tangents with an empty global scatter. An assembled
        # diagonal alone loses each incident element's largest local entry.
        ref elements = assembly.typed_elements
        ref offsets = assembly.elem_dof_offsets
        var scatter = ElementScatterMap()
        scatter.elem_count = len(elements)
        scatter.elem_dof_start = offsets.copy()
        scatter.elem_slot_start.resize(len(elements) + 1, 0)
        scatter.dof_term_start.resize(len(assembly.elem_dof_pool) + 1, 0)
        scatter.elem_unit_terms.resize(len(elements), True)
        var capture = SparseAssembler(scatter^, 0)
        capture.capture_element_rayleigh = True
        for e in range(len(elements)):
            var width = offsets[e + 1] - offsets[e]
            capture.element_rayleigh_index.append(e)
            capture.element_rayleigh_tangents.append(List[Float64](length=width * width, fill=0.0))
        var u = List[Float64](length=model.total_dofs, fill=0.0)
        var force = List[Float64](length=model.total_dofs, fill=0.0)
        var profile = AnalysisProfile()
        var f2 = ForceBeamColumn2dScratch()
        var f3 = Frame3dAssemblyScratch()
        var scratch = AssemblyScratch()
        assemble_global_stiffness_and_internal_native_soa(
            assembly,
            domain.assembly,
            profile,
            ActiveElementLoadState(),
            offsets,
            model.elem_free_pool,
            assembly.frame2d_elem_indices,
            assembly.quad_elem_indices,
            0.0,
            u,
            f2,
            f3,
            scratch,
            capture,
            force,
            initial_wall_tangent=True,
            initial_element_tangent=True,
            record_events=False,
        )
        uniaxial_revert_trial_all(domain.assembly.uniaxial_states)
        domain.assembly.shell_cache.shell.rebars.revert()
        fiber_section2d_revert_trial_runtime_all(domain.assembly.fiber_section_defs)
        domain.assembly.gpu_fibers.revert()
        fiber_section3d_revert_trial_runtime_all(domain.assembly.fiber_section3d_defs)
        domain.assembly.shell_cache.revert_trial()
        for e in range(len(elements)):
            if elements[e].type == "AutoConstraint":
                continue
            var largest = stats.accumulate(
                capture.element_rayleigh_tangents[e], offsets[e + 1] - offsets[e]
            )
            for p in range(assembly.elem_node_offsets[e], assembly.elem_node_offsets[e + 1]):
                nodal_stiffness[assembly.elem_node_pool[p]] += largest
    var global_penalty = auto_penalty_value(stats.average(), options.orders_of_magnitude)
    var report = String()
    if options.verbose:
        var fixed = len(model.prescribed_dofs)
        for node in assembly.typed_nodes:
            fixed += node.constraint_count
        report += String(
            "AutoConstraint Handler report:\n+ SP Constraints:\n   + ",
            fixed,
            " constraints handled with the Transformation method\n+ MP Constraints:\n   + ",
            group_count,
            " constraints handled with the Penalty method\n",
        )
        if options.user_penalty:
            report += String(
                "   + Uniform User-Defined penalty = ", options.user_penalty.value(), "\n"
            )
        else:
            report += String(
                "   + Global Penalty values:\n      + KMIN = ",
                stats.minimum,
                "\n      + KMAX = ",
                stats.maximum,
                "\n      + KAVG = ",
                stats.average(),
                "\n      + PVAL = ",
                global_penalty,
                "\n   + Automatic Penalty values for each MP Constraint:\n",
            )
    domain.assembly.auto_constraint_weights.resize(group_count, 0.0)
    ref cache = domain.assembly.shell_cache.continuum
    for i in range(group_count):
        ref group = assembly.auto_groups[i]
        var penalty = options.user_penalty.or_else(global_penalty)
        if not options.user_penalty:
            var local = max(nodal_stiffness[group.retained], nodal_stiffness[group.constrained])
            if local > 0.0:
                penalty = auto_penalty_value(local, options.orders_of_magnitude)
            if options.verbose:
                report += String("      + MP(tag = ", i, ") = ", penalty, "\n")
        domain.assembly.auto_constraint_weights[i] = penalty
        ref entry = cache.entries[cache.index_by_element[assembly.elem_id_to_index[group.element]]]
        for j in range(len(group.tangent)):
            entry.element.stiffness[j] = penalty * group.tangent[j]
    if options.verbose:
        _ = external_call["write", c_ssize_t](
            c_int(2), report.as_c_string_span().ptr(), report.byte_length()
        )
