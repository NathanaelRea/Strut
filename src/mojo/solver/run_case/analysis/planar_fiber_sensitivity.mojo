"""Direct differentiation of static displacement-based planar fiber beams."""

from std.math import atan2, hypot
from elements.beam_integration import beam_integration_is_supported, beam_integration_rule
from materials.uniaxial.core import UniMaterialDef, UniMaterialTypeTag
from sections.section_integration_2d import WideFlangeDefinition
from solver.run_case.analysis_context import AnalysisDomain, AnalysisModel
from solver.run_case.input_types import StaticSensitivityParameter
from solver.run_case.linear_solver_backend import LinearSolverBackend, solve

comptime Pair = SIMD[DType.float64, 2]
comptime Basic = SIMD[DType.float64, 4]


struct HardeningGradient(ImplicitlyCopyable):
    var modulus: Float64
    var strength: Float64
    var isotropic: Float64
    var kinematic: Float64

    def __init__(out self, property: String):
        self.modulus = Float64(property == "E")
        self.strength = Float64(property in ["Fy", "fy", "sigmaY"])
        self.isotropic = Float64(property in ["Hiso", "H_iso"])
        self.kinematic = Float64(property in ["Hkin", "H_kin"])


def _hardening_gradient(
    material: UniMaterialDef,
    parameter: HardeningGradient,
    strain: Float64,
    strain_gradient: Float64,
    committed: Pair,
    history: Pair,
) -> Tuple[Float64, Pair]:
    # The conditional derivative uses zero strain gradient. The same return
    # mapping with the solved strain gradient advances the history derivative.
    var modulus = material.p0
    var relative = modulus * (strain - committed[0]) - material.p3 * committed[0]
    var yield_excess = abs(relative) - (material.p1 + material.p2 * committed[1])
    var elastic_gradient = parameter.modulus * (strain - committed[0]) + modulus * (
        strain_gradient - history[0]
    )
    if yield_excess <= -2.220446049250313e-16 * modulus:
        return (elastic_gradient, history)
    var direction = -1.0 if relative < 0.0 else 1.0
    var back_stress_gradient = parameter.kinematic * committed[0] + material.p3 * history[0]
    var excess_gradient = (elastic_gradient - back_stress_gradient) * direction - (
        parameter.strength + parameter.isotropic * committed[1] + material.p2 * history[1]
    )
    var denominator = modulus + material.p2 + material.p3
    var increment = yield_excess / denominator
    var increment_gradient = (
        excess_gradient * denominator
        - yield_excess * (parameter.modulus + parameter.isotropic + parameter.kinematic)
    ) / (denominator * denominator)
    return (
        elastic_gradient
        - (modulus * increment_gradient + parameter.modulus * increment) * direction,
        history + Pair(direction, 1.0) * increment_gradient,
    )


@fieldwise_init
struct BeamKinematics(ImplicitlyCopyable):
    var length: Float64
    var cosine: Float64
    var sine: Float64
    var chord_length: Float64
    var chord_cosine: Float64
    var chord_sine: Float64
    var displacement: Basic
    var length_gradient: Float64
    var cosine_gradient: Float64
    var sine_gradient: Float64
    var displacement_gradient: Basic

    def basic_gradient(self, delta: Pair, rotations: Pair) -> Basic:
        var axial = self.cosine * delta[0] + self.sine * delta[1]
        var lateral = -self.sine * delta[0] + self.cosine * delta[1]
        var length_gradient = self.chord_cosine * axial + self.chord_sine * lateral
        var angle_gradient = (
            self.chord_cosine * lateral - self.chord_sine * axial
        ) / self.chord_length
        return Basic(
            length_gradient, rotations[0] - angle_gradient, rotations[1] - angle_gradient, 0.0
        )

    def force_at_end(self, force: Basic) -> Pair:
        var shear = (force[1] + force[2]) / self.chord_length
        var axial = self.chord_cosine * force[0] + self.chord_sine * shear
        var transverse = self.chord_sine * force[0] - self.chord_cosine * shear
        return Pair(
            self.cosine * axial - self.sine * transverse,
            self.sine * axial + self.cosine * transverse,
        )

    def force_shape_gradient(self, force: Basic) -> Pair:
        var ca = self.chord_cosine
        var sa = self.chord_sine
        var current_length = self.chord_length
        var moments = force[1] + force[2]
        var local_x = ca * force[0] + sa * moments / current_length
        var local_y = sa * force[0] - ca * moments / current_length
        # CorotCrdTransf2d evaluates this term with the local displacement
        # held fixed and adds the derivative of the initial coordinate basis.
        var dlocal_x = (
            sa * sa * force[0] / current_length
            - 2.0 * ca * sa * moments / (current_length * current_length)
        ) * self.length_gradient
        var dlocal_y = (
            -ca * sa * force[0] / current_length
            - (2.0 * sa * sa - 1.0) * moments / (current_length * current_length)
        ) * self.length_gradient
        return Pair(
            self.cosine_gradient * local_x
            - self.sine_gradient * local_y
            + self.cosine * dlocal_x
            - self.sine * dlocal_y,
            self.sine_gradient * local_x
            + self.cosine_gradient * local_y
            + self.sine * dlocal_x
            + self.cosine * dlocal_y,
        )


def _beam_kinematics(
    dx: Float64, dy: Float64, delta: Pair, rotations: Pair, coordinate_gradient: Pair
) -> BeamKinematics:
    var length = hypot(dx, dy)
    var c = dx / length
    var s = dy / length
    var local_x = c * delta[0] + s * delta[1]
    var local_y = -s * delta[0] + c * delta[1]
    var chord_x = length + local_x
    var chord_length = hypot(chord_x, local_y)
    var ca = chord_x / chord_length
    var sa = local_y / chord_length
    var angle = atan2(local_y, chord_x)
    var dlength = c * coordinate_gradient[0] + s * coordinate_gradient[1]
    var dc = (coordinate_gradient[0] - c * dlength) / length
    var ds = (coordinate_gradient[1] - s * dlength) / length
    var dlocal_x = dc * delta[0] + ds * delta[1]
    var dlocal_y = -ds * delta[0] + dc * delta[1]
    var dangle = (ca * dlocal_y - sa * (dlength + dlocal_x)) / chord_length
    return BeamKinematics(
        length,
        c,
        s,
        chord_length,
        ca,
        sa,
        Basic(chord_length - length, rotations[0] - angle, rotations[1] - angle, 0.0),
        dlength,
        dc,
        ds,
        Basic(ca * (dlength + dlocal_x) + sa * dlocal_y - dlength, -dangle, -dangle, 0.0),
    )


def _wf_fiber_gradient(profile: WideFlangeDefinition, y: Float64, property: String) -> Pair:
    var ddepth = Float64(property in ["d", "db"])
    var dwidth = Float64(property in ["bf", "b"])
    var dflange = Float64(property == "tf")
    var dweb = Float64(property == "tw")
    var depth = profile.dimensions[0]
    var flange_thickness = profile.dimensions[3]
    var web_depth = depth - 2.0 * flange_thickness
    # Section assembly sorts condensed fibers by position. Recover the
    # integration derivative from each fiber's coordinate in the profile.
    if profile.counts[1] > 0 and abs(y) > 0.5 * web_depth:
        var direction = -1.0 if y < 0.0 else 1.0
        var flange_fraction = (0.5 * depth - abs(y)) / flange_thickness
        return Pair(
            direction * (0.5 * ddepth - flange_fraction * dflange),
            (profile.dimensions[2] * dflange + flange_thickness * dwidth)
            / Float64(profile.counts[1]),
        )
    var dweb_depth = ddepth - 2.0 * dflange
    if web_depth == 0.0:
        # The condensed web carries the sum of the area derivatives for the
        # coincident fibers. Its location derivative is multiplied by zero area.
        return Pair(0.0, profile.dimensions[1] * dweb_depth)
    return Pair(
        (y / web_depth) * dweb_depth,
        (profile.dimensions[1] * dweb_depth + web_depth * dweb) / Float64(profile.counts[0]),
    )


def _global_gradient[
    commit: Bool
](
    model: AnalysisModel,
    domain: AnalysisDomain,
    parameter: StaticSensitivityParameter,
    mut history: Dict[Int, List[Pair]],
    mut global_values: List[Float64],
) raises:
    ref assembly = model.assembly
    for index in range(len(assembly.typed_elements)):
        ref element = assembly.typed_elements[index]
        ref section_input = assembly.typed_sections_by_id[element.section]
        ref section = domain.assembly.fiber_section_defs[
            assembly.fiber_section_index_by_id[element.section]
        ]
        var profile = section_input.wide_flange.value()
        # Each copy retains the last property activated by this parameter.
        var section_property = String("")
        var material_property = String("")
        for target, name in parameter.beam_section_properties:
            if target == element.id:
                section_property = name
        for target, name in parameter.beam_material_properties:
            if target == element.id:
                material_property = name
        var material_gradient = HardeningGradient(material_property)
        var node_i = assembly.typed_nodes[element.node_index_1]
        var node_j = assembly.typed_nodes[element.node_index_2]
        ref dofs = assembly.elem_dof_pool
        var offset = assembly.elem_dof_offsets[index]
        var ix = dofs[offset]
        var iy = dofs[offset + 1]
        var ir = dofs[offset + 2]
        var jx = dofs[offset + 3]
        var jy = dofs[offset + 4]
        var jr = dofs[offset + 5]
        var dcoordinate = Pair(0.0)
        if parameter.coordinate:
            var (tag, axis) = parameter.coordinate.value()
            dcoordinate[axis - 1] = Float64(tag == node_j.id) - Float64(tag == node_i.id)
        ref u = domain.u
        var kinematics = _beam_kinematics(
            node_j.x - node_i.x,
            node_j.y - node_i.y,
            Pair(u[jx] - u[ix], u[jy] - u[iy]),
            Pair(u[ir], u[jr]),
            dcoordinate,
        )
        var length = kinematics.length
        var basic = kinematics.displacement
        var dbasic = kinematics.displacement_gradient
        comptime if commit:
            dbasic += kinematics.basic_gradient(
                Pair(global_values[jx] - global_values[ix], global_values[jy] - global_values[iy]),
                Pair(global_values[ir], global_values[jr]),
            )
        dbasic = (dbasic - basic * (kinematics.length_gradient / length)) / length
        var count = section.fiber_count
        var offset_in_section = (
            assembly.elem_uniaxial_offsets[index] - section.runtime_state_offset_base
        )
        var first_instance = offset_in_section // count
        if index not in history:
            var gradients: List[Pair] = []
            gradients.resize(count * element.num_int_pts, Pair(0.0))
            history[index] = gradients^
        ref gradients = history[index]
        var positions: List[Float64] = []
        var weights: List[Float64] = []
        beam_integration_rule(element.integration, element.num_int_pts, positions, weights)
        var force = Basic(0.0)
        var gradient = Basic(0.0)
        for point in range(element.num_int_pts):
            var shape = Pair(6.0 * positions[point] - 4.0, 6.0 * positions[point] - 2.0)
            var curvature = (shape[0] * basic[1] + shape[1] * basic[2]) / length
            var curvature_gradient = shape[0] * dbasic[1] + shape[1] * dbasic[2]
            var resultant = Pair(0.0)
            var dresultant = Pair(0.0)
            for lane in range(count):
                var fiber = section.fallback_nonlinear_indices[lane]
                var relative_y = section.nonlinear_y_rel[fiber]
                var area = section.nonlinear_area[fiber]
                ref material = section.nonlinear_mat_defs[fiber]
                var fiber_geometry = _wf_fiber_gradient(
                    profile, relative_y + section.y_bar, section_property
                )
                var deformation_gradient = dbasic[0] - relative_y * curvature_gradient
                var instance = first_instance + point
                var response = section.runtime_other_states.response(instance, lane, False)
                var committed = section.runtime_other_states.committed_hardening_state(
                    instance, lane
                )
                var state_index = point * count + lane
                comptime if commit:
                    var (_, updated) = _hardening_gradient(
                        material,
                        material_gradient,
                        response.strain,
                        deformation_gradient - fiber_geometry[0] * curvature,
                        committed,
                        gradients[state_index],
                    )
                    gradients[state_index] = updated
                else:
                    var (stress_gradient, _) = _hardening_gradient(
                        material,
                        material_gradient,
                        response.strain,
                        0.0,
                        committed,
                        gradients[state_index],
                    )
                    var conditional_force = (
                        area * stress_gradient + fiber_geometry[1] * response.stress
                    )
                    var geometry_force = response.tangent * area * fiber_geometry[0] * curvature
                    var deformation_force = response.tangent * area * deformation_gradient
                    resultant += Pair(1.0, -relative_y) * (response.stress * area)
                    dresultant += Pair(
                        conditional_force + deformation_force - geometry_force,
                        -relative_y * (conditional_force + deformation_force)
                        - response.stress * area * fiber_geometry[0]
                        + (relative_y + section.y_bar) * geometry_force,
                    )
            comptime if not commit:
                force += (
                    Basic(resultant[0], shape[0] * resultant[1], shape[1] * resultant[1], 0.0)
                    * weights[point]
                )
                gradient += (
                    Basic(dresultant[0], shape[0] * dresultant[1], shape[1] * dresultant[1], 0.0)
                    * weights[point]
                )
        comptime if not commit:
            var end_force = kinematics.force_at_end(gradient) + kinematics.force_shape_gradient(
                force
            )
            global_values[ix] += end_force[0]
            global_values[iy] += end_force[1]
            global_values[ir] -= gradient[1]
            global_values[jx] -= end_force[0]
            global_values[jy] -= end_force[1]
            global_values[jr] -= gradient[2]


def compute_planar_fiber_sensitivities(
    model: AnalysisModel,
    domain: AnalysisDomain,
    parameters: List[StaticSensitivityParameter],
    free: List[Int],
    mut backend: LinearSolverBackend,
    mut history: Dict[Int, Dict[Int, List[Pair]]],
    mut displacements: Dict[Int, List[Float64]],
) raises:
    # LoadControl reuses the final Newton factorization. Compute before
    # committing the section trials so both material history banks are live.
    if not backend.factorized or model.has_transformation_mpc:
        raise Error("planar fiber sensitivity requires a factored system with fixed supports")
    ref assembly = model.assembly
    if assembly.ndm != 2 or assembly.ndf != 3:
        raise Error("planar fiber sensitivity requires a 2D frame with three DOFs per node")
    for element in assembly.typed_elements:
        if (
            element.type != "dispBeamColumn2d"
            or element.geom_transf != "Corotational"
            or element.axial_equilibrium
        ):
            raise Error("planar fiber sensitivity requires Corotational displacement beam elements")
        if not beam_integration_is_supported(element.integration, element.num_int_pts):
            raise Error("planar fiber sensitivity requires a regular beam integration rule")
        ref section = assembly.typed_sections_by_id[element.section]
        if (
            not section.wide_flange
            or section.wide_flange.value().counts[2] != 1
            or section.wide_flange.value().counts[3] != 1
        ):
            raise Error("planar fiber sensitivity requires uniaxial wide-flange sections")
        ref definition = domain.assembly.fiber_section_defs[
            assembly.fiber_section_index_by_id[element.section]
        ]
        if (
            definition.fiber_count == 0
            or len(definition.fallback_nonlinear_indices) != definition.fiber_count
        ):
            raise Error("planar fiber sensitivity requires Hardening fibers")
        for material in definition.nonlinear_mat_defs:
            if material.mat_type != UniMaterialTypeTag.Hardening:
                raise Error("planar fiber sensitivity requires Hardening fibers")
    for parameter in parameters:
        if parameter.tag not in history:
            history[parameter.tag] = {}
        ref gradient_history = history[parameter.tag]
        var gradient: List[Float64] = []
        gradient.resize(model.total_dofs, 0.0)
        _global_gradient[False](model, domain, parameter, gradient_history, gradient)
        if parameter.nodal_load:
            var (node, dof) = parameter.nodal_load.value()
            var target = assembly.id_to_index[node] * assembly.ndf + dof - 1
            # OpenSees LoadControl::formSensitivityRHS uses a unit entry
            # for the selected load DOF regardless of the pattern factor.
            gradient[target] += 1.0
        var rhs = List[Float64](capacity=len(free))
        for global_dof in free:
            rhs.append(gradient[global_dof])
        var solution: List[Float64] = []
        solve(backend, rhs, solution)
        for dof in range(model.total_dofs):
            gradient[dof] = 0.0
        for i in range(len(free)):
            gradient[free[i]] = solution[i]
        _global_gradient[True](model, domain, parameter, gradient_history, gradient)
        displacements[parameter.tag] = gradient^
