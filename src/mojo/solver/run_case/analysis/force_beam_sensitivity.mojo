"""Static displacement-control sensitivities for planar Steel01 fiber sections."""

from std.math import hypot
from elements.beam_integration import beam_integration_is_supported, beam_integration_rule
from elements.force_beam_column2d import _force_beam_column2d_section_history_offset
from materials.uniaxial.core import UniMaterialDef
from sections.fiber2d import FiberSection2dDef
from sections.section_integration_2d import WideFlangeDefinition
from solver.run_case.analysis.planar_fiber_sensitivity import (
    Basic,
    BeamKinematics,
    Pair,
    _beam_kinematics,
    _wf_fiber_gradient,
)
from solver.run_case.analysis_context import AnalysisDomain, AnalysisModel
from solver.run_case.input_types import StaticSensitivityParameter
from solver.run_case.linear_solver_backend import LinearSolverBackend, solve
from tag_types import ElementTypeTag, GeomTransfTag, UniMaterialTypeTag


struct Steel01Gradient(ImplicitlyCopyable):
    var modulus: Float64
    var strength: Float64
    var hardening: Float64

    def __init__(out self, property: String):
        self.modulus = Float64(property == "E")
        self.strength = Float64(property in ["Fy", "fy", "sigmaY"])
        self.hardening = Float64(property == "b")

    def stress(
        self,
        material: UniMaterialDef,
        strain: Float64,
        strain_gradient: Float64,
        strain_committed: Float64,
        stress_committed: Float64,
        history: Pair,
    ) -> Float64:
        var fy = material.p0
        var modulus = material.p1
        var b = material.p2
        var elastic = stress_committed + modulus * (strain - strain_committed)
        var center = (b * modulus) * strain
        var half_width = fy * (1.0 - b)
        var upper = center + half_width
        var lower = center - half_width
        var center_gradient = (
            self.modulus * b * strain
            + modulus * self.hardening * strain
            + modulus * b * strain_gradient
        )
        var width_gradient = self.strength * (1.0 - b) - fy * self.hardening
        # Steel01's sensitivity applies a tolerance on the upper bound only.
        if upper < elastic and abs(upper - elastic) > 1.0e-5:
            return center_gradient + width_gradient
        if lower > elastic:
            return center_gradient - width_gradient
        return (
            history[1]
            + self.modulus * (strain - strain_committed)
            + modulus * (strain_gradient - history[0])
        )


def _section_gradient[
    commit: Bool
](
    section: FiberSection2dDef,
    profile: WideFlangeDefinition,
    section_property: String,
    material_gradient: Steel01Gradient,
    offset: Int,
    curvature: Float64,
    section_gradient: Pair,
    mut history: List[Pair],
    history_offset: Int,
) -> Pair:
    var result = Pair(0.0)
    for i in range(section.fiber_count):
        var y = section.nonlinear_y_rel[i]
        var area = section.nonlinear_area[i]
        var shape = _wf_fiber_gradient(profile, y + section.y_bar, section_property)
        var slot = offset + i
        var strain_gradient = 0.0
        comptime if commit:
            strain_gradient = section_gradient[0] - y * section_gradient[1] - shape[0] * curvature
        var stress_gradient = material_gradient.stress(
            section.nonlinear_mat_defs[i],
            section.runtime_eps_t[slot],
            strain_gradient,
            section.runtime_eps_c[slot],
            section.runtime_sig_c[slot],
            history[history_offset + i],
        )
        comptime if commit:
            history[history_offset + i] = Pair(strain_gradient, stress_gradient)
        else:
            var stress = section.runtime_sig_t[slot]
            var conditional = stress_gradient * area
            result += Pair(conditional, -y * conditional)
            var area_gradient = stress * shape[1]
            result += Pair(area_gradient, -y * area_gradient)
            if shape[0] != 0.0:
                var tangent = section.runtime_tangent_t[slot] * area * curvature
                result[0] -= shape[0] * tangent
                result[1] += -(stress * area) * shape[0] + (y + section.y_bar) * shape[0] * tangent
    return result


def _force_gradient[
    commit: Bool
](
    model: AnalysisModel,
    domain: AnalysisDomain,
    parameter: StaticSensitivityParameter,
    mut history: Dict[Int, List[Pair]],
    mut nodal_values: List[Float64],
) raises:
    ref assembly = model.assembly
    ref state = domain.assembly.force_basic_q
    for index in range(len(assembly.typed_elements)):
        ref beam = assembly.typed_elements[index]
        ref sec = domain.assembly.fiber_section_defs[
            assembly.fiber_section_index_by_id[beam.section]
        ]
        var profile = assembly.typed_sections_by_id[beam.section].wide_flange.value()
        var section_property = String("")
        var material_property = String("")
        for target, name in parameter.beam_section_properties:
            if target == beam.id:
                section_property = name
        for target, name in parameter.beam_material_properties:
            if target == beam.id:
                material_property = name
        var material_gradient = Steel01Gradient(material_property)
        var n = beam.num_int_pts
        var count = sec.fiber_count
        var first_fiber = assembly.elem_uniaxial_offsets[index] - sec.runtime_state_offset_base
        if index not in history:
            history[index] = List[Pair](length=n * count, fill=Pair(0.0))
        ref gradients = history[index]

        ref i = assembly.typed_nodes[beam.node_index_1]
        ref j = assembly.typed_nodes[beam.node_index_2]
        var dx = j.x - i.x
        var dy = j.y - i.y
        var length = hypot(dx, dy)
        var offset = assembly.elem_dof_offsets[index]
        ref dofs = assembly.elem_dof_pool
        var ix = dofs[offset]
        var iy = dofs[offset + 1]
        var ir = dofs[offset + 2]
        var jx = dofs[offset + 3]
        var jy = dofs[offset + 4]
        var jr = dofs[offset + 5]
        var kinematics = BeamKinematics(
            length,
            dx / length,
            dy / length,
            length,
            1.0,
            0.0,
            Basic(0.0),
            0.0,
            0.0,
            0.0,
            Basic(0.0),
        )
        if beam.geom_tag == GeomTransfTag.Corotational:
            ref u = domain.u
            kinematics = _beam_kinematics(
                dx, dy, Pair(u[jx] - u[ix], u[jy] - u[iy]), Pair(u[ir], u[jr]), Pair(0.0)
            )

        var basic_offset = assembly.force_basic_offsets[index]
        var curvature_offset = basic_offset + 3 + n
        var section_offset = basic_offset + _force_beam_column2d_section_history_offset(n)
        # The basic tangent is stored immediately before the initialized flag.
        var tangent = section_offset - 10
        var positions: List[Float64] = []
        var weights: List[Float64] = []
        beam_integration_rule(beam.integration, n, positions, weights)
        var section_forces = List[Pair](length=n, fill=Pair(0.0))
        var compatibility = Basic(0.0)
        for point in range(n):
            var p = first_fiber + point * count
            var kappa = state[curvature_offset + point]
            var ds = _section_gradient[False](
                sec,
                profile,
                section_property,
                material_gradient,
                p,
                kappa,
                Pair(0.0),
                gradients,
                point * count,
            )
            section_forces[point] = ds
            var flexibility = section_offset + 6 * point + 2
            var f00 = state[flexibility]
            var f01 = state[flexibility + 1]
            var f11 = state[flexibility + 2]
            var f10 = state[flexibility + 3]
            var weighted_length = weights[point] * length
            var axial = (f00 * ds[0] + f01 * ds[1]) * weighted_length
            var bending = (f10 * ds[0] + f11 * ds[1]) * weighted_length
            var x = positions[point]
            compatibility += Basic(axial, (x - 1.0) * bending, x * bending, 0.0)
        comptime if commit:
            compatibility += kinematics.basic_gradient(
                Pair(nodal_values[jx] - nodal_values[ix], nodal_values[jy] - nodal_values[iy]),
                Pair(nodal_values[ir], nodal_values[jr]),
            )
        var force = Basic(
            state[tangent] * compatibility[0]
            + state[tangent + 1] * compatibility[1]
            + state[tangent + 2] * compatibility[2],
            state[tangent + 3] * compatibility[0]
            + state[tangent + 4] * compatibility[1]
            + state[tangent + 5] * compatibility[2],
            state[tangent + 7] * compatibility[0]
            + state[tangent + 8] * compatibility[1]
            + state[tangent + 6] * compatibility[2],
            0.0,
        )
        comptime if commit:
            for point in range(n):
                var x = positions[point]
                var ds = Pair(force[0], (x - 1.0) * force[1] + x * force[2]) - section_forces[point]
                var flexibility = section_offset + 6 * point + 2
                var f00 = state[flexibility]
                var f01 = state[flexibility + 1]
                var f11 = state[flexibility + 2]
                var f10 = state[flexibility + 3]
                var ds_displacement = Pair(f00 * ds[0] + f01 * ds[1], f10 * ds[0] + f11 * ds[1])
                _ = _section_gradient[True](
                    sec,
                    profile,
                    section_property,
                    material_gradient,
                    first_fiber + point * count,
                    state[curvature_offset + point],
                    ds_displacement,
                    gradients,
                    point * count,
                )
        else:
            var end_force = kinematics.force_at_end(force)
            nodal_values[ix] += end_force[0]
            nodal_values[iy] += end_force[1]
            nodal_values[ir] -= force[1]
            nodal_values[jx] -= end_force[0]
            nodal_values[jy] -= end_force[1]
            nodal_values[jr] -= force[2]


def compute_force_beam_sensitivities(
    model: AnalysisModel,
    domain: AnalysisDomain,
    parameters: List[StaticSensitivityParameter],
    free: List[Int],
    control: Int,
    negative_reference_load: List[Float64],
    reference_displacement: Float64,
    mut backend: LinearSolverBackend,
    mut history: Dict[Int, Dict[Int, List[Pair]]],
    mut displacements: Dict[Int, List[Float64]],
    mut load_factors: Dict[Int, Float64],
    reset_load_factors: Bool,
) raises:
    ref assembly = model.assembly
    if assembly.ndm != 2 or assembly.ndf != 3 or model.has_transformation_mpc:
        raise Error("force-beam sensitivity requires a 2D frame with fixed supports")
    for beam in assembly.typed_elements:
        if (
            beam.type_tag != ElementTypeTag.ForceBeamColumn2d
            or beam.geom_tag not in [GeomTransfTag.Linear, GeomTransfTag.Corotational]
            or not beam_integration_is_supported(beam.integration, beam.num_int_pts)
        ):
            raise Error("force-beam sensitivity requires linear or corotational forceBeamColumn2d")
        ref input = assembly.typed_sections_by_id[beam.section]
        if not input.wide_flange or input.mixed_point_count != 0:
            raise Error("force-beam sensitivity requires wide-flange fiber sections")
        ref section = domain.assembly.fiber_section_defs[
            assembly.fiber_section_index_by_id[beam.section]
        ]
        if (
            section.fiber_count == 0
            or len(section.steel01_nonlinear_indices) != section.fiber_count
        ):
            raise Error(
                "force-beam sensitivity requires Steel01 fibers without isotropic hardening"
            )
        for material in section.nonlinear_mat_defs:
            if material.mat_type != UniMaterialTypeTag.Steel01:
                raise Error("force-beam sensitivity requires Steel01 fibers")
    for parameter in parameters:
        if parameter.coordinate or parameter.nodal_load:
            raise Error("force-beam sensitivity requires section or material parameters")
        if parameter.tag not in history:
            history[parameter.tag] = {}
        ref gradient_history = history[parameter.tag]
        var values = List[Float64](length=model.total_dofs, fill=0.0)
        _force_gradient[False](model, domain, parameter, gradient_history, values)
        var old_factor = 0.0 if reset_load_factors else load_factors.get(parameter.tag, 0.0)
        var rhs = List[Float64](capacity=len(free))
        for i in range(len(free)):
            rhs.append(values[free[i]] - old_factor * negative_reference_load[i])
        var solution: List[Float64] = []
        solve(backend, rhs, solution)
        # DisplacementControl saves the displacement sensitivity from the RHS
        # with the preceding load-factor gradient, before correcting that gradient.
        load_factors[parameter.tag] = old_factor - (
            solution[control] / reference_displacement if reference_displacement != 0.0 else 0.0
        )
        for dof in range(model.total_dofs):
            values[dof] = 0.0
        for i in range(len(free)):
            values[free[i]] = solution[i]
        _force_gradient[True](model, domain, parameter, gradient_history, values)
        displacements[parameter.tag] = values^
