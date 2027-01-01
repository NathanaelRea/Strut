from solver.assembly.context import ActiveElementLoadState
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.assembly.frame_mass import (
    add_frame_excitation,
    add_rotational_frame_excitation,
)
from tag_types import ElementLoadTypeTag, PatternTypeTag, TimeSeriesTypeTag
from std.memory import Pointer
from solver.run_case.analysis_context import AnalysisModel
from solver.simd_contiguous import copy_float64_contiguous
from std.collections import List
from std.os import abort

from solver.run_case.helpers import _collapse_load_keeping_restrained, _update_active_nodal_load
from solver.run_case.input_types import (
    ElementInput,
    ElementLoadInput,
    NodalLoadInput,
    NodeInput,
    StageInput,
    UniformExcitationInput,
)
from solver.run_case.loader import _build_element_load_index, resolve_uniform_excitations
from solver.time_series import TimeSeriesInput, eval_time_series_input, find_time_series_input
from solver.dof import node_dof_index, require_dof_in_range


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


@always_inline
def uniform_excitation_acceleration(
    excitation: UniformExcitationInput,
    time: Float64,
    series: List[TimeSeriesInput],
    values: List[Float64],
    times: List[Float64],
) raises -> Float64:
    if time >= 0.0:
        return excitation.factor * eval_time_series_input(
            series[excitation.accel], time, values, times
        )
    return 0.0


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
    mut cache: SurfaceAssemblyCache,
    frame_excitation_scale: Float64 = 2.0,
) raises:
    var inertia: List[Float64] = []
    inertia.resize(len(mass), 0.0)
    cache.clear_excitation()
    ref frame_masses = cache.frame_masses
    for excitation in excitations:
        var accel = uniform_excitation_acceleration(
            excitation, t, time_series, time_series_values, time_series_times
        )
        if excitation.direction <= ndm:
            for idx in range(excitation.direction - 1, len(mass), ndf):
                inertia[idx] -= mass[idx] * accel
            cache.continuum.add_brick_excitation(excitation.direction - 1, accel, inertia)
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
            cache.continuum.add_brick_excitation(-1, accel, inertia, influence)
            add_rotational_frame_excitation(
                frame_masses, influence, frame_excitation_scale, inertia
            )
    if has_transformation_mpc:
        var reduced = _collapse_load_keeping_restrained(
            inertia, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
        )
        # Recorders subtract the reduced solve vector. Restore the original
        # nodal distribution for reactions at retained and constrained DOFs.
        for i in range(len(mass)):
            inertia[i] = reduced[i] - inertia[i]
        cache.excitation_reaction_correction = inertia^
        inertia = reduced^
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


@fieldwise_init
struct StageLoads[origin: Origin[mut=False]](Movable):
    var model: Pointer[AnalysisModel, Self.origin]
    var pattern_name: String
    var pattern_type: Int
    var series_index: Int
    var excitations: List[UniformExcitationInput]
    var constant_elements: List[ElementLoadInput]
    var pattern_elements: List[ElementLoadInput]
    var constant_nodal: List[Float64]
    var pattern_nodal: List[Float64]
    var extra_plain: List[PlainPatternLoads]

    def validate_transient(self):
        if self.pattern_type != PatternTypeTag.Plain and not self.has_uniform_excitation():
            abort("unsupported pattern type: " + self.pattern_name)

    @always_inline
    def has_uniform_excitation(self) -> Bool:
        return self.pattern_type == PatternTypeTag.UniformExcitation

    @always_inline
    def has_reference_series(self) -> Bool:
        return self.series_index >= 0

    @always_inline
    def reference_factor(self, time: Float64) raises -> Float64:
        if not self.has_reference_series():
            return 1.0
        ref model = self.model[]
        return eval_time_series_input(
            model.time_series[self.series_index],
            time,
            model.time_series_values,
            model.time_series_times,
        )

    def plain_factor(self, time: Float64) raises -> Float64:
        if self.pattern_type != PatternTypeTag.Plain:
            return 0.0
        return self.reference_factor(time)

    def has_pattern_elements(self) -> Bool:
        return len(self.pattern_elements) > 0 or has_plain_pattern_element_loads(self.extra_plain)

    def load_control_factor(self, time: Float64) raises -> Float64:
        return self.reference_factor(time) if self.has_reference_series() else time

    def linear_reference_derivative(self, integrator_name: String) -> Float64:
        if not self.has_reference_series():
            return 1.0
        var series = self.model[].time_series[self.series_index]
        if series.type_tag != TimeSeriesTypeTag.Linear:
            abort(integrator_name + " requires a Linear reference time series")
        return series.factor * series.pattern_scale

    def elements_at(self, time: Float64, factor: Float64) raises -> ActiveElementLoadState:
        ref model = self.model[]
        return build_active_element_load_state(
            self.constant_elements,
            self.pattern_elements,
            factor,
            model.assembly.typed_elements,
            model.assembly.elem_id_to_index,
            model.assembly.ndm,
            model.assembly.ndf,
            self.extra_plain,
            time,
            model.time_series,
            model.time_series_values,
            model.time_series_times,
        )

    def reference_elements(self, factor: Float64) raises -> ActiveElementLoadState:
        ref assembly = self.model[].assembly
        return build_active_element_load_state(
            self.constant_elements,
            self.pattern_elements,
            factor,
            assembly.typed_elements,
            assembly.elem_id_to_index,
            assembly.ndm,
            assembly.ndf,
        )

    def reference_nodal_values(self, factor: Float64) -> List[Float64]:
        return build_active_nodal_load(self.constant_nodal, self.pattern_nodal, factor)

    def add_extra_plain_nodal(self, time: Float64, mut nodal: List[Float64]) raises:
        ref model = self.model[]
        add_plain_pattern_nodal_loads(
            self.extra_plain,
            time,
            model.time_series,
            model.time_series_values,
            model.time_series_times,
            nodal,
        )

    def add_extra_plain(
        self,
        time: Float64,
        mut nodal: List[Float64],
        mut elements: List[ElementLoadInput],
    ) raises:
        ref model = self.model[]
        self.add_extra_plain_nodal(time, nodal)
        append_plain_pattern_element_loads(
            self.extra_plain,
            time,
            model.time_series,
            model.time_series_values,
            model.time_series_times,
            elements,
        )

    def static_linear_loads(self) raises -> Tuple[List[Float64], ActiveElementLoadState]:
        if len(self.extra_plain) == 0:
            var factor = self.reference_factor(1.0)
            return Tuple(self.reference_nodal_values(factor), self.reference_elements(factor))
        # Static linear adds supplemental patterns to the constant loads before the reference.
        var nodal = self.constant_nodal.copy()
        var elements = self.constant_elements.copy()
        self.add_extra_plain(1.0, nodal, elements)
        var factor = self.reference_factor(1.0)
        ref assembly = self.model[].assembly
        return Tuple(
            build_active_nodal_load(nodal, self.pattern_nodal, factor),
            build_active_element_load_state(
                elements,
                self.pattern_elements,
                factor,
                assembly.typed_elements,
                assembly.elem_id_to_index,
                assembly.ndm,
                assembly.ndf,
            ),
        )

    @always_inline
    def reference_nodal[
        normalize_zero: Bool = True
    ](self, factor: Float64, mut active: List[Float64]):
        _update_active_nodal_load[normalize_zero](
            self.constant_nodal, self.pattern_nodal, factor, active
        )

    @always_inline
    def plain_nodal_at[
        normalize_zero: Bool = True
    ](self, time: Float64, factor: Float64, mut active: List[Float64],) raises:
        self.reference_nodal[normalize_zero](factor, active)
        self.add_extra_plain_nodal(time, active)

    @always_inline
    def prepare_excitation(self, include_reference: Bool, mut active: List[Float64]):
        if include_reference:
            self.reference_nodal(1.0, active)
        else:
            copy_float64_contiguous(active, self.constant_nodal, len(active))

    def add_excitation_at(
        self,
        time: Float64,
        mass: List[Float64],
        ndf: Int,
        has_transformation_mpc: Bool,
        mpc_row_offsets: List[Int],
        mpc_dof_pool: List[Int],
        mpc_coeff_pool: List[Float64],
        mut active: List[Float64],
        mut cache: SurfaceAssemblyCache,
        frame_excitation_scale: Float64 = 2.0,
    ) raises:
        ref model = self.model[]
        add_uniform_excitation_load(
            self.excitations,
            time,
            model.time_series,
            model.time_series_values,
            model.time_series_times,
            mass,
            model.assembly.typed_nodes,
            model.assembly.ndm,
            ndf,
            has_transformation_mpc,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            active,
            cache,
            frame_excitation_scale,
        )

    def static_excitation_at(
        self,
        time: Float64,
        has_transformation_mpc: Bool,
        mpc_coeff_pool: List[Float64],
        mut active: List[Float64],
        mut cache: SurfaceAssemblyCache,
    ) raises:
        ref model = self.model[]
        active.resize(model.total_dofs, 0.0)
        self.prepare_excitation(False, active)
        self.add_excitation_at(
            time,
            model.M_total,
            model.assembly.ndf,
            has_transformation_mpc,
            model.mpc_row_offsets,
            model.mpc_dof_pool,
            mpc_coeff_pool,
            active,
            cache,
        )

    def set_initial_velocity(self, free: List[Int], ndf: Int, mut velocity: List[Float64]):
        set_uniform_excitation_initial_velocity(self.excitations, free, ndf, velocity)

    def clear_pattern(mut self):
        self.pattern_name = "Plain"
        self.pattern_type = PatternTypeTag.Plain
        self.series_index = -1
        self.excitations.clear()
        self.pattern_elements.clear()
        self.extra_plain.clear()
        self.pattern_nodal.resize(self.model[].total_dofs, 0.0)
        for i in range(len(self.pattern_nodal)):
            self.pattern_nodal[i] = 0.0

    def fold(mut self, committed_factor: Float64, time: Float64) raises:
        if self.pattern_type == PatternTypeTag.Plain:
            self.constant_nodal = self.reference_nodal_values(committed_factor)
            append_scaled_element_loads(
                self.constant_elements, self.pattern_elements, committed_factor
            )
            # Keep the original nodal-then-element supplemental order.
            self.fold_extra_plain(time)
        self.clear_pattern()

    def fold_extra_plain(mut self, time: Float64) raises:
        ref model = self.model[]
        add_plain_pattern_nodal_loads(
            self.extra_plain,
            time,
            model.time_series,
            model.time_series_values,
            model.time_series_times,
            self.constant_nodal,
        )
        append_plain_pattern_element_loads(
            self.extra_plain,
            time,
            model.time_series,
            model.time_series_values,
            model.time_series_times,
            self.constant_elements,
        )

    def stage_nodal(
        self,
        loads: List[NodalLoadInput],
        collapse: Bool,
    ) raises -> List[Float64]:
        ref model = self.model[]
        return _build_stage_nodal_force_vector(
            loads,
            model.assembly.id_to_index,
            model.assembly.joint3d_auxiliary,
            model.assembly.ndf,
            model.total_dofs,
            collapse,
            model.mpc_row_offsets,
            model.mpc_dof_pool,
            model.mpc_coeff_pool,
        )

    def replace_pattern(
        mut self,
        stage: StageInput,
        inherit_missing_loads: Bool,
        collapse: Bool,
        has_coupled_elements: Bool,
    ) raises:
        var has_nodal = len(stage.loads) > 0
        var has_elements = len(stage.element_loads) > 0
        if not stage.pattern.has_pattern:
            if not inherit_missing_loads and (has_nodal or has_elements):
                abort("staged analysis stage loads require an explicit stage pattern")
            return
        ref model = self.model[]
        self.extra_plain.clear()
        if stage.pattern.type_tag == PatternTypeTag.Plain:
            if not stage.pattern.has_time_series:
                abort("pattern missing time_series")
            self.series_index = find_time_series_input(model.time_series, stage.pattern.time_series)
            if self.series_index < 0:
                abort("time_series tag not found")
            if has_nodal:
                self.pattern_nodal = self.stage_nodal(stage.loads, collapse)
            elif not inherit_missing_loads:
                for i in range(len(self.pattern_nodal)):
                    self.pattern_nodal[i] = 0.0
            if has_elements:
                self.pattern_elements = stage.element_loads.copy()
            elif not inherit_missing_loads:
                self.pattern_elements.clear()
            self.pattern_name = "Plain"
            self.pattern_type = PatternTypeTag.Plain
            self.excitations.clear()
        elif stage.pattern.type_tag == PatternTypeTag.UniformExcitation:
            if has_elements or (has_nodal and not has_coupled_elements):
                abort("UniformExcitation does not support these concurrent loads")
            self.excitations = resolve_uniform_excitations(
                stage.pattern.excitations,
                model.time_series,
                model.assembly.ndm,
                model.assembly.ndf,
            )
            self.pattern_nodal = self.stage_nodal(stage.loads, collapse)
            self.pattern_elements.clear()
            self.pattern_name = "UniformExcitation"
            self.pattern_type = PatternTypeTag.UniformExcitation
            self.series_index = -1
        elif stage.pattern.type_tag == PatternTypeTag.`None`:
            if has_nodal or has_elements:
                abort("None pattern does not support nodal/element loads")
            self.clear_pattern()
        else:
            abort("unsupported staged pattern type: " + stage.pattern.type)
        for plain in stage.additional_plain_patterns:
            var index = find_time_series_input(model.time_series, plain.time_series)
            if index < 0:
                abort("Plain pattern time_series tag not found")
            var nodal: List[Float64] = []
            if len(plain.loads) > 0:
                nodal = self.stage_nodal(plain.loads, collapse)
            self.extra_plain.append(PlainPatternLoads(index, nodal^, plain.element_loads.copy()))


def _build_stage_nodal_force_vector(
    loads: List[NodalLoadInput],
    id_to_index: List[Int],
    joint3d_auxiliary: Dict[Int, Int],
    ndf: Int,
    total_dofs: Int,
    has_transformation_mpc: Bool,
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
    mpc_coeff_pool: List[Float64],
) raises -> List[Float64]:
    var F_stage: List[Float64] = []
    F_stage.resize(total_dofs, 0.0)
    for i in range(len(loads)):
        var load = loads[i]
        var node_id = load.node
        if node_id >= len(id_to_index) or id_to_index[node_id] < 0:
            abort("load node not found")
        var dof = load.dof
        var node = id_to_index[node_id]
        # Live stages arrive after input loading has expanded the Joint3D center.
        if dof > 6 and node in joint3d_auxiliary:
            node = joint3d_auxiliary[node]
            dof -= 6
        require_dof_in_range(dof, ndf, "load")
        var idx = node_dof_index(node, dof, ndf)
        F_stage[idx] += load.value
    if has_transformation_mpc:
        return _collapse_load_keeping_restrained(
            F_stage, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool
        )
    return F_stage^
