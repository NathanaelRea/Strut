from solver.assembly.context import ActiveElementLoadState
from solver.assembly.frame_mass import (
    FrameMass,
    add_frame_excitation,
    add_rotational_frame_excitation,
    clear_frame_excitation,
)
from tag_types import ElementLoadTypeTag
from std.collections import List
from std.os import abort

from solver.run_case.helpers import _collapse_load_keeping_restrained
from solver.run_case.input_types import (
    ElementInput,
    ElementLoadInput,
    NodeInput,
    UniformExcitationInput,
)
from solver.run_case.loader import _build_element_load_index
from solver.time_series import TimeSeriesInput, eval_time_series_input


@fieldwise_init
struct PlainPatternLoads(Movable):
    var series: Int
    var nodal: List[Float64]
    var elemental: List[ElementLoadInput]


def add_plain_pattern_nodal_loads(
    patterns: List[PlainPatternLoads],
    time: Float64,
    series: List[TimeSeriesInput],
    values: List[Float64],
    times: List[Float64],
    mut active: List[Float64],
) raises:
    for index in range(len(patterns)):
        ref pattern = patterns[index]
        if len(pattern.nodal) == 0:
            continue
        var factor = eval_time_series_input(series[pattern.series], time, values, times)
        for i in range(len(active)):
            active[i] += factor * pattern.nodal[i]


def has_plain_pattern_element_loads(patterns: List[PlainPatternLoads]) -> Bool:
    for index in range(len(patterns)):
        ref pattern = patterns[index]
        if len(pattern.elemental) != 0:
            return True
    return False


@always_inline
def _scaled_element_load(load: ElementLoadInput, scale: Float64) -> ElementLoadInput:
    var scaled = ElementLoadInput(
        load.element,
        load.type,
        load.type_tag,
        load.wy * scale,
        load.wz * scale,
        load.wx * scale,
        load.py * scale,
        load.pz * scale,
        load.px * scale,
        load.x,
    )
    scaled.thermal = load.thermal
    if load.thermal_history:
        load.thermal_history.value().sample(scale, scaled.thermal)
    else:
        scaled.thermal.scale(scale)
    return scaled^


def build_active_nodal_load(
    const_load: List[Float64], pattern_load: List[Float64], pattern_scale: Float64
) -> List[Float64]:
    if len(const_load) != len(pattern_load):
        abort("nodal load vectors must have the same size")
    var active_load: List[Float64] = []
    active_load.resize(len(const_load), 0.0)
    for i in range(len(const_load)):
        active_load[i] = const_load[i] + pattern_scale * pattern_load[i]
    return active_load^


def add_uniform_excitation_load(
    excitations: List[UniformExcitationInput],
    t: Float64,
    time_series: List[TimeSeriesInput],
    time_series_values: List[Float64],
    time_series_times: List[Float64],
    mass: List[Float64],
    nodes: List[NodeInput],
    ndm: Int,
    ndf: Int,
    has_transformation_mpc: Bool,
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
    mpc_coeff_pool: List[Float64],
    mut load: List[Float64],
    mut frame_masses: List[FrameMass],
    frame_excitation_scale: Float64 = 2.0,
) raises:
    var inertia: List[Float64] = []
    inertia.resize(len(mass), 0.0)
    clear_frame_excitation(frame_masses)
    for excitation in excitations:
        var accel = (
            excitation.factor
            * eval_time_series_input(
                time_series[excitation.accel], t, time_series_values, time_series_times
            ) if t
            >= 0.0 else 0.0
        )
        if excitation.direction <= ndm:
            for idx in range(excitation.direction - 1, len(mass), ndf):
                inertia[idx] -= mass[idx] * accel
            add_frame_excitation(
                frame_masses, excitation.direction - 1, accel, frame_excitation_scale, inertia
            )
        else:
            var influence = List[Float64](length=len(mass), fill=0.0)
            for i in range(len(nodes)):
                ref node = nodes[i]
                for j in range(ndf):
                    var index = i * ndf + j
                    influence[index] = accel * excitation.rotation_component(
                        j + 1, ndm, node.x, node.y, node.z
                    )
                    inertia[index] -= mass[index] * influence[index]
            add_rotational_frame_excitation(
                frame_masses, influence, frame_excitation_scale, inertia
            )
    if has_transformation_mpc:
        inertia = _collapse_load_keeping_restrained(
            inertia, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
        )
    for i in range(len(mass)):
        load[i] += inertia[i]


def set_uniform_excitation_initial_velocity(
    excitations: List[UniformExcitationInput],
    free: List[Int],
    ndf: Int,
    mut velocity: List[Float64],
):
    for excitation in excitations:
        if excitation.initial_velocity != 0.0:
            for i in range(len(free)):
                if free[i] % ndf + 1 == excitation.direction:
                    velocity[i] = excitation.initial_velocity


def append_scaled_element_loads(
    mut dst: List[ElementLoadInput],
    src: List[ElementLoadInput],
    scale: Float64,
):
    for i in range(len(src)):
        # A zero-factor SelfWeight still replaces the element's default body force.
        if scale != 0.0 or src[i].type_tag in [
            ElementLoadTypeTag.SelfWeight,
            ElementLoadTypeTag.SurfaceLoader,
            ElementLoadTypeTag.ShellThermal,
        ]:
            dst.append(_scaled_element_load(src[i], scale))


def append_plain_pattern_element_loads(
    patterns: List[PlainPatternLoads],
    time: Float64,
    series: List[TimeSeriesInput],
    values: List[Float64],
    times: List[Float64],
    mut active: List[ElementLoadInput],
) raises:
    for index in range(len(patterns)):
        ref pattern = patterns[index]
        if len(pattern.elemental) != 0:
            var factor = eval_time_series_input(series[pattern.series], time, values, times)
            append_scaled_element_loads(active, pattern.elemental, factor)


def build_active_element_load_state(
    const_element_loads: List[ElementLoadInput],
    pattern_element_loads: List[ElementLoadInput],
    pattern_scale: Float64,
    typed_elements: List[ElementInput],
    elem_id_to_index: List[Int],
    ndm: Int,
    ndf: Int,
    patterns: List[PlainPatternLoads] = [],
    time: Float64 = 0.0,
    series: List[TimeSeriesInput] = [],
    values: List[Float64] = [],
    times: List[Float64] = [],
) raises -> ActiveElementLoadState:
    var active_element_loads = const_element_loads.copy()
    append_scaled_element_loads(active_element_loads, pattern_element_loads, pattern_scale)
    append_plain_pattern_element_loads(patterns, time, series, values, times, active_element_loads)
    var active_elem_load_offsets: List[Int] = []
    var active_elem_load_pool: List[Int] = []
    _build_element_load_index(
        active_element_loads,
        typed_elements,
        elem_id_to_index,
        ndm,
        ndf,
        active_elem_load_offsets,
        active_elem_load_pool,
    )
    var active_state = ActiveElementLoadState()
    active_state.time = time
    active_state.factor = pattern_scale
    active_state.element_loads = active_element_loads^
    active_state.elem_load_offsets = active_elem_load_offsets^
    active_state.elem_load_pool = active_elem_load_pool^
    return active_state^
