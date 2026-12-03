from std.math import hypot, sqrt, tan
from materials.uniaxial.limit_state import three_point_capacity
from materials.uniaxial.core import UniMaterialState
from solver.dof import node_dof_index
from solver.assembly.context import AssemblyModel, ActiveElementLoadState
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.run_case.recorder.responses import (
    _beam2d_element_force_global,
    _beam2d_force_global_to_local,
)
from tag_types import GeomTransfTag


def _elastic_column_local_force(
    model: AssemblyModel,
    loads: ActiveElementLoadState,
    u: List[Float64],
    index: Int,
    component: Int,
) raises -> Float64:
    ref elem = model.typed_elements[index]
    ref section = model.typed_sections_by_id[elem.section]
    var use_local = section.timoshenko or elem.geom_tag == GeomTransfTag.Corotational
    var force = _beam2d_element_force_global(
        index,
        elem,
        model.typed_nodes,
        model.typed_sections_by_id,
        model.ndf,
        u,
        loads.element_loads,
        loads.elem_load_offsets,
        loads.elem_load_pool,
        1.0,
        local=use_local,
    )
    if use_local:
        return force[component]
    return _beam2d_force_global_to_local(
        model.typed_nodes[elem.node_index_1], model.typed_nodes[elem.node_index_2], force
    )[component]


def _curve_deformation(
    model: AssemblyModel,
    u: List[Float64],
    element: Int,
    first_dof: Int,
    second_dof: Int,
    inverse_length: Float64,
) -> Float64:
    if first_dof >= 0:
        return abs(u[second_dof] - u[first_dof]) * inverse_length
    ref elem = model.typed_elements[element]
    var i = elem.node_index_1
    var j = elem.node_index_2
    var dx = model.typed_nodes[j].x - model.typed_nodes[i].x
    var dy = model.typed_nodes[j].y - model.typed_nodes[i].y
    var length = hypot(dx, dy)
    var ux = u[node_dof_index(j, 1, model.ndf)] - u[node_dof_index(i, 1, model.ndf)]
    var uy = u[node_dof_index(j, 2, model.ndf)] - u[node_dof_index(i, 2, model.ndf)]
    var chord_rotation = (dx * uy - dy * ux) / (length * length)
    return max(
        abs(u[node_dof_index(i, 3, model.ndf)] - chord_rotation),
        abs(u[node_dof_index(j, 3, model.ndf)] - chord_rotation),
    )


def _curve_force(
    model: AssemblyModel,
    loads: ActiveElementLoadState,
    u: List[Float64],
    element: Int,
    spring: Float64,
    kind: Float64,
) raises -> Float64:
    if kind == 0.0:
        return abs(spring)
    return abs(_elastic_column_local_force(model, loads, u, element, 1 if kind == 1.0 else 0))


def _shear_capacity(
    values: List[Float64],
    offset: Int,
    deform: Float64,
    axial: Float64,
    shift: Float64,
) -> Float64:
    if deform < 0.01:
        return 9.9e9
    var rho = values[offset]
    var fc = values[offset + 1]
    var b = values[offset + 2]
    var h = values[offset + 3]
    var d = values[offset + 4]
    return max(
        0.0,
        500.0
        * (0.03 + shift + 4.0 * rho - deform - 0.025 * axial / b / h / (fc / 1000.0))
        * (b * d * sqrt(fc) / 1000.0),
    )


def _shear_descending(
    values: List[Float64],
    offset: Int,
    force: Float64,
    deform: Float64,
    axial: Float64,
    inverse_length: Float64,
) -> Float64:
    var flexural = values[offset + 6]
    if flexural <= 0.0 or values[offset + 9] != 2.0:
        return flexural
    var angle = tan(65.0 * 3.14159265358979323846 / 180.0)
    var axial_drift = 0.04 * (1.0 + angle * angle) / (angle + axial / values[offset + 5] / angle)
    var series = -force * inverse_length / (axial_drift - deform)
    return 1.0 / (1.0 / series - 1.0 / flexural)


def _rotation_shear_limits(
    model: AssemblyModel,
    loads: ActiveElementLoadState,
    u: List[Float64],
    values: List[Float64],
    offset: Int,
    column: Int,
    force: Float64,
    rotation: Float64,
) raises -> Tuple[Float64, Float64, Float64]:
    var shear = values[offset]
    var threshold = values[offset + 1]
    var mode = Int(values[offset + 2])
    var slope = values[offset + 6]
    var residual = values[offset + 7]
    var ratio = 0.2
    if mode != 0:
        var b = values[offset + 15]
        var d = values[offset + 16]
        var gross = b * values[offset + 17]
        var spacing = values[offset + 19]
        var bars = values[offset + 20]
        var transverse = values[offset + 24]
        var fc = values[offset + 25]
        var root_fc = sqrt(fc * 1000.0)
        var axial = abs(_elastic_column_local_force(model, loads, u, column, 0))
        var axial_ratio = axial / (gross * fc)
        var spacing_ratio = spacing / d
        var shear_ratio = force / (b * d) / (root_fc / 1000.0)
        var delta = values[offset + 28]
        if mode == 1:
            threshold = max(
                0.006, 0.026515 - 0.033432 * axial_ratio - 0.009963 * spacing_ratio + delta
            )
        elif mode in [2, 3]:
            var limit = 0.044 - 0.017 * spacing_ratio - 0.021 * axial_ratio - 0.002 * shear_ratio
            threshold = max(0.009, limit + delta) if mode == 2 else max(
                0.00405, 0.45 * limit + delta
            )
        else:
            var limit = 0.032 - 0.014 * spacing_ratio - 0.017 * axial_ratio - 0.0016 * shear_ratio
            threshold = max(0.0, (limit if mode == 4 else 0.45 * limit) + delta)
        if shear == 0.0:
            var moment = abs(_elastic_column_local_force(model, loads, u, column, 2))
            var moment_ratio = moment / (force * d)
            var concrete = (
                0.8
                * gross
                * (6.0 * root_fc / moment_ratio)
                * sqrt(1.0 + axial * 1000.0 / (6.0 * root_fc * gross))
                / 1000.0
            )
            shear = concrete + (transverse * spacing * b) * values[offset + 27] * d / spacing
        ratio = max(0.362283 - 0.170283 * spacing_ratio, 0.0)
        if slope == 0.0:
            var drift = max(
                -0.158370
                - 15.437656 * transverse
                - 0.009391 * (values[offset + 22] / values[offset + 23])
                + 0.697682 * (values[offset + 21] / gross)
                + 0.582667 * (values[offset + 26] * bars / (fc * gross)),
                0.02,
            )
            slope = -force / (drift * values[offset + 18])
    if residual == -1.0:
        residual = force * ratio
    elif residual < 0.0:
        residual = abs(force * residual)
    var exceeds_shear = (values[offset] == 0.0 or shear > 0.0) and force >= shear
    return (0.0 if rotation >= threshold or exceeds_shear else 1.0e300, slope, residual)


def _curve_limits(
    model: AssemblyModel,
    loads: ActiveElementLoadState,
    u: List[Float64],
    values: List[Float64],
    offset: Int,
    column: Int,
    force: Float64,
    deform: Float64,
    inverse_length: Float64,
    kind: Float64,
    shift: Float64,
) raises -> Tuple[Float64, Float64, Float64]:
    if kind == 3.0:
        return _rotation_shear_limits(model, loads, u, values, offset, column, force, deform)
    var residual = values[offset + 7]
    if kind != 1.0:
        return (three_point_capacity(values, offset, deform), values[offset + 6], residual)
    var axial = abs(_elastic_column_local_force(model, loads, u, column, 0))
    return (
        _shear_capacity(values, offset, deform, axial, shift),
        _shear_descending(values, offset, force, deform, axial, inverse_length),
        residual,
    )


def commit_limit_surfaces(
    cache: SurfaceAssemblyCache,
    model: AssemblyModel,
    loads: ActiveElementLoadState,
    u: List[Float64],
    mut states: List[UniMaterialState],
) raises:
    for index in cache.limit_state_indices:
        ref definition = model.uniaxial_defs[model.uniaxial_state_defs[index]]
        ref values = definition.parameters.value()[]
        var strain = states[index].eps_t
        var stress = states[index].sig_t
        ref history = states[index].limit_state[0]
        var deform = _curve_deformation(
            model,
            u,
            history.reference_element,
            history.first_dof,
            history.second_dof,
            history.inverse_length,
        )
        if history.axial:
            var force = history.raw_stress
            if values[10] == 1.0:
                force = abs(
                    _elastic_column_local_force(model, loads, u, history.reference_element, 1)
                )
            elif values[10] == 2.0:
                force = _elastic_column_local_force(model, loads, u, history.reference_element, 0)
            var angle = tan(65.0 * 3.14159265358979323846 / 180.0)
            var drift = deform - definition.p5
            if drift <= 0.0:
                drift = 1.0e-9
            var capacity = max(
                values[7],
                ((1.0 + angle * angle) / (25.0 * drift) - angle) * values[0] * angle,
            )
            history.check_axial(capacity, force, values[7])
            var reported = history.axial_response(
                history.raw_strain, history.raw_stress, states[index].tangent_t
            )
            states[index].eps_t = reported[0]
            states[index].sig_t = reported[1]
            states[index].tangent_t = reported[2]
            continue
        var force = _curve_force(model, loads, u, history.reference_element, stress, values[10])
        var limits = _curve_limits(
            model,
            loads,
            u,
            values,
            0,
            history.reference_element,
            force,
            deform,
            history.inverse_length,
            definition.p4,
            definition.p5,
        )
        history.check_limit(strain, stress, limits[0], force, limits[1], limits[2])
    for index in cache.pinching_limit_state_indices:
        ref definition = model.uniaxial_defs[model.uniaxial_state_defs[index]]
        ref values = definition.parameters.value()[]
        ref history = states[index].pinching_limit_state[0]
        var deform = _curve_deformation(
            model,
            u,
            history.reference_element,
            history.drift_i,
            history.drift_j,
            history.drift_inverse_length,
        )
        var force = _curve_force(
            model,
            loads,
            u,
            history.reference_element,
            history.trial.stress,
            values[35],
        )
        var limits = _curve_limits(
            model,
            loads,
            u,
            values,
            25,
            history.reference_element,
            force,
            deform,
            history.drift_inverse_length,
            definition.p4,
            definition.p5,
        )
        var axial = 0.0
        if history.calibration_element >= 0 and history.trial.state == 0 and force >= limits[0]:
            axial = abs(
                _elastic_column_local_force(model, loads, u, history.calibration_element, 0)
            )
        history.commit(limits[0], limits[1], limits[2], values, axial, force)
