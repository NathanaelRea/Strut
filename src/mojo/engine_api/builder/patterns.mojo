from solver.run_case.load_state import append_scaled_element_loads
from solver.time_series import TimeSeriesInput, eval_time_series_input, find_time_series_input
from tag_types import AnalysisTypeTag, IntegratorTypeTag, PatternTypeTag, TimeSeriesTypeTag
from engine_api.builder.patterns_state import PatternLoadQueries, ThermalLoadQuery
from engine_api.case_builder import CaseBuilder, require_builder
from engine_api.builder.patterns_state import PlainDefinition, SeriesDefinition
from solver.run_case.input_types import (
    ElementLoadInput,
    NodalLoadInput,
    PatternDisplacementInput,
    PatternInput,
    PlainPatternInput,
    PrescribedPressureInput,
    StageInput,
    SupportMotionInput,
    UniformExcitationInput,
)


def add_series(
    mut self: CaseBuilder,
    var series: TimeSeriesInput,
    var values: List[Float64] = [],
    var times: Optional[List[Float64]] = None,
    generated: Bool = False,
) raises:
    require_builder(series.tag >= 0)
    var tag = series.tag
    if tag in self.patterns_state.series:
        require_builder(not generated and self.patterns_state.series[tag].generated)
        var replacement = next_series_tag(self)
        ref previous = self.patterns_state.series[tag]
        var old_input = previous.input
        old_input.tag = replacement
        var old_values = previous.values.copy()
        var old_times = previous.times.copy()
        self.patterns_state.series[replacement] = SeriesDefinition(
            old_input, True, old_values^, old_times^
        )
        self.patterns_state.tags.append(replacement)
        _retag_generated_series(self, tag, replacement)
        series.replaces_tag = True
    else:
        self.patterns_state.tags.append(tag)
    self.patterns_state.series[tag] = SeriesDefinition(series, generated, values^, times^)


def _retag_pattern(mut pattern: PatternInput, old: Int, new: Int):
    if pattern.time_series == old:
        pattern.time_series = new
    for i in range(len(pattern.excitations)):
        if pattern.excitations[i].accel == old:
            pattern.excitations[i].accel = new


def _retag_motion(mut motion: SupportMotionInput, old: Int, new: Int):
    if motion.time_series == old:
        motion.time_series = new
    if motion.velocity_series == old:
        motion.velocity_series = new
    if motion.acceleration_series == old:
        motion.acceleration_series = new


def _retag_generated_series(mut self: CaseBuilder, old: Int, new: Int) raises:
    _retag_pattern(self.input.pattern, old, new)
    for tag in self.patterns_state.pattern_tags:
        if (
            tag in self.patterns_state.excitation_series
            and self.patterns_state.excitation_series[tag] == old
        ):
            self.patterns_state.excitation_series[tag] = new
        if tag in self.patterns_state.load_queries:
            ref rows = self.patterns_state.load_queries[tag]
            if rows.time_series == old:
                rows.time_series = new
    for i in range(len(self.patterns_state.earlier_plain)):
        _retag_pattern(self.patterns_state.earlier_plain[i].pattern, old, new)
    var tags: List[Int] = []
    for tag in self.patterns_state.ground_motions.keys():
        tags.append(tag)
    for tag in tags:
        _retag_motion(self.patterns_state.ground_motions[tag], old, new)
    for i in range(len(self.patterns_state.imposed_motions)):
        _retag_motion(self.patterns_state.imposed_motions[i], old, new)
    for i in range(len(self.input.stages)):
        ref stage = self.input.stages[i]
        _retag_pattern(stage.pattern, old, new)
        for j in range(len(stage.additional_plain_patterns)):
            if stage.additional_plain_patterns[j].time_series == old:
                stage.additional_plain_patterns[j].time_series = new
        ref displacements = stage.analysis.supplemental.pattern_displacements
        for j in range(len(displacements)):
            if displacements[j].time_series == old:
                displacements[j].time_series = new
        for j in range(len(stage.analysis.supplemental.support_motions)):
            _retag_motion(stage.analysis.supplemental.support_motions[j], old, new)


def next_series_tag(self: CaseBuilder) -> Int:
    if len(self.patterns_state.tags) == 0:
        return 1
    var largest = self.patterns_state.tags[0]
    for tag in self.patterns_state.tags:
        largest = max(largest, tag)
    return largest + 1


def add_plain_pattern(
    mut self: CaseBuilder, tag: Int, var series: Int, factor: Float64 = 1.0
) raises:
    require_builder(tag >= 0 and series in self.patterns_state.series)
    require_builder(tag not in self.patterns_state.pattern_tags)
    if factor != 1.0:
        ref source = self.patterns_state.series[series]
        var scaled = source.input
        scaled.tag = next_series_tag(self)
        scaled.pattern_scale *= factor
        scaled.replaces_tag = False
        var values = source.values.copy()
        var times = source.times.copy()
        add_series(self, scaled, values^, times^, generated=True)
        series = scaled.tag
    if self.input.pattern.has_pattern:
        require_builder(self.input.pattern.type_tag == PatternTypeTag.Plain)
        self.patterns_state.earlier_plain.append(
            PlainDefinition(
                self.patterns_state.active_plain_tag,
                self.input.pattern,
                self.input.loads.copy(),
                self.input.element_loads.copy(),
            )
        )
    self.patterns_state.pattern_tags.append(tag)
    self.patterns_state.load_queries[tag] = PatternLoadQueries(series)
    self.input.pattern = PatternInput()
    self.input.loads.clear()
    self.input.element_loads.clear()
    self.input.pattern.has_pattern = True
    self.input.pattern.has_time_series = True
    self.input.pattern.time_series = series
    self.patterns_state.active_plain_tag = tag


def track_element_load(mut rows: PatternLoadQueries, class_tag: Int, payload: ElementLoadInput):
    rows.element_loads.append((payload.element, class_tag))
    rows.element_data_offsets.append(len(rows.element_data))
    # OpenSees reports each load's getData vector, including its local axis order.
    if class_tag == 3:
        rows.element_data.extend([payload.wy, payload.wx])
    elif class_tag == 4:
        rows.element_data.extend([payload.py, payload.px, payload.x])
    elif class_tag == 5:
        rows.element_data.extend([payload.wy, payload.wz, payload.wx])
    elif class_tag == 6:
        rows.element_data.extend([payload.py, payload.pz, payload.px, payload.x])
    elif class_tag in [7, 9]:
        rows.element_data.append(0.0)
    elif class_tag == 8:
        rows.element_data.extend([payload.wy, payload.wz, payload.wx, payload.py])
    elif class_tag == 10:
        rows.element_data.extend([payload.wx, payload.wy, payload.wz])
    elif class_tag == 13:
        var profile = payload.thermal
        var y_end = profile.locations[1]
        var t_end = profile.temperatures[1]
        for i in range(1, 5):
            var fraction = 0.25 * Float64(i)
            profile.locations[i] = profile.locations[0] + fraction * (y_end - profile.locations[0])
            profile.temperatures[i] = profile.temperatures[0] + fraction * (
                t_end - profile.temperatures[0]
            )
        profile.count = 5
        rows.thermal_loads.append(ThermalLoadQuery(len(rows.element_data), profile, None))
        for i in range(5):
            rows.element_data.append(0.0)
            rows.element_data.append(profile.locations[i])
        for _ in range(15):
            rows.element_data.append(0.0)
    elif class_tag in [11, 14]:
        var profile = payload.thermal
        profile.expand_shell_linear()
        if profile.count == 5:
            for i in range(4, 0, -1):
                profile.temperatures[2 * i] = profile.temperatures[i]
                profile.locations[2 * i] = profile.locations[i]
            for i in range(1, 9, 2):
                profile.temperatures[i] = (
                    profile.temperatures[i - 1] + profile.temperatures[i + 1]
                ) / 2.0
                profile.locations[i] = (profile.locations[i - 1] + profile.locations[i + 1]) / 2.0
            profile.count = 9
        rows.thermal_loads.append(
            ThermalLoadQuery(len(rows.element_data), profile, payload.thermal_history)
        )
        for i in range(9):
            rows.element_data.append(0.0)
            rows.element_data.append(profile.locations[i])


def apply_element_load_queries(mut self: CaseBuilder, time: Float64) raises:
    self.patterns_state.applied_nodal_loads.clear()
    self.patterns_state.last_application_time = time
    for tag in self.patterns_state.pattern_tags:
        if tag in self.patterns_state.excitation_series:
            ref series = self.patterns_state.series[self.patterns_state.excitation_series[tag]]
            var applied_time = self.patterns_state.frozen_excitations.get(tag, time)
            var value = (
                self.patterns_state.excitation_factors[tag]
                * series.factor_at(applied_time) if applied_time
                >= 0.0 else 0.0
            )
            var direction = self.patterns_state.excitation_directions[tag]
            var excitation = UniformExcitationInput(direction, -1, 0.0, 1.0)
            for mass in self.input.masses:
                var coefficient = 1.0 if mass.dof == direction else 0.0
                if direction > self.dimension:
                    ref node = self.nodes[mass.node]
                    coefficient = excitation.rotation_component(
                        mass.dof, self.dimension, node.x, node.y, node.z
                    )
                if coefficient != 0.0:
                    var key = (mass.node, mass.dof)
                    self.patterns_state.applied_nodal_loads[key] = (
                        self.patterns_state.applied_nodal_loads.get(key, 0.0)
                        - mass.value * value * coefficient
                    )
            continue
        if tag not in self.patterns_state.load_queries:
            continue
        ref rows = self.patterns_state.load_queries[tag]
        if not rows.frozen:
            rows.applied_factor = self.patterns_state.series[rows.time_series].factor_at(time)
        var offset = 0
        for i in range(len(rows.node_tags)):
            var node = rows.node_tags[i]
            var width = self.nodes[node].ndf
            for dof in range(width):
                var key = (node, dof + 1)
                self.patterns_state.applied_nodal_loads[key] = (
                    self.patterns_state.applied_nodal_loads.get(key, 0.0)
                    + rows.applied_factor * rows.node_data[offset + dof]
                )
            offset += width
        for load in rows.thermal_loads:
            var profile = load.profile
            if load.history:
                load.history.value().sample(rows.applied_factor, profile)
            else:
                profile.scale(rows.applied_factor)
            for i in range(profile.count):
                rows.element_data[load.data_offset + 2 * i] = profile.temperatures[i]


def freeze_element_load_queries(mut self: CaseBuilder) raises:
    for tag in self.patterns_state.pattern_tags:
        if (
            tag in self.patterns_state.excitation_series
            and tag not in self.patterns_state.frozen_excitations
        ):
            self.patterns_state.frozen_excitations[tag] = self.patterns_state.last_application_time
        if tag in self.patterns_state.load_queries:
            self.patterns_state.load_queries[tag].frozen = True


def finish_series(mut self: CaseBuilder) raises:
    sort(self.patterns_state.tags)
    for tag in self.patterns_state.tags:
        ref definition = self.patterns_state.series[tag]
        var series = definition.input
        if series.type_tag in [
            TimeSeriesTypeTag.Path,
            TimeSeriesTypeTag.SimulatedRandomProcess,
            TimeSeriesTypeTag.DiscretizedRandomProcess,
        ]:
            series.values_offset = len(self.input.time_series_values)
            series.values_count = len(definition.values)
            for value in definition.values:
                self.input.time_series_values.append(value)
            if definition.times:
                series.time_offset = len(self.input.time_series_times)
                for time in definition.times.value():
                    self.input.time_series_times.append(time)
                    series.time_count += 1
        self.input.time_series.append(series)
    for index in range(len(self.input.dampings)):
        ref damping = self.input.dampings[index]
        if damping.factor_ts_tag >= 0:
            damping.factor_ts_index = find_time_series_input(
                self.input.time_series, damping.factor_ts_tag
            )
            require_builder(damping.factor_ts_index >= 0)


def freeze_plain_pattern_sps(mut self: CaseBuilder):
    if not self.input.analysis.tcl_static_plain_handler and not (
        self.analysis_state.transient_analysis
        and self.input.analysis.constraints == "Transformation"
    ):
        return
    if len(self.input.pattern.sp_constraints) > 0:
        self.patterns_state.frozen_plain_sps[
            self.patterns_state.active_plain_tag
        ] = self.input.pattern.sp_constraints.copy()
    for index in range(len(self.patterns_state.earlier_plain)):
        ref plain = self.patterns_state.earlier_plain[index]
        if len(plain.pattern.sp_constraints) > 0:
            self.patterns_state.frozen_plain_sps[plain.tag] = plain.pattern.sp_constraints.copy()


def stage_plain_patterns(self: CaseBuilder, mut stage: StageInput) raises:
    stage.pattern = self.input.pattern
    stage.loads = self.input.loads.copy()
    stage.element_loads = self.input.element_loads.copy()
    var transform_displacements = (
        self.analysis_state.transient_analysis and stage.analysis.constraints == "Transformation"
    )
    if transform_displacements:
        _add_pattern_displacements(stage.pattern, stage.analysis.supplemental.pattern_displacements)
        stage.pattern.sp_constraints.clear()
    var reference_index = -1
    if (
        stage.analysis.type_tag == AnalysisTypeTag.StaticNonlinear
        and stage.analysis.integrator_tag != IntegratorTypeTag.LoadControl
        and stage.pattern.has_pattern
        and stage.pattern.type_tag == PatternTypeTag.Plain
        and self.patterns_state.series[stage.pattern.time_series].input.type_tag
        == TimeSeriesTypeTag.Constant
    ):
        for i in range(len(self.patterns_state.earlier_plain)):
            ref candidate = self.patterns_state.earlier_plain[i]
            if self.patterns_state.series[candidate.pattern.time_series].input.type_tag == (
                TimeSeriesTypeTag.Linear
            ):
                stage.pattern = candidate.pattern
                stage.loads = candidate.loads.copy()
                stage.element_loads = candidate.element_loads.copy()
                reference_index = i
                break
    if self.patterns_state.removed_pattern and not stage.pattern.has_pattern:
        stage.pattern.has_pattern = True
        stage.pattern.type = "None"
        stage.pattern.type_tag = PatternTypeTag.`None`
    if len(self.patterns_state.frozen_plain_sps) > 0:
        for tag in self.patterns_state.frozen_plain_sps.keys():
            ref frozen = self.patterns_state.frozen_plain_sps[tag]
            if transform_displacements:
                # A support without a driving series holds its last committed
                # displacement even when loadConst resets the domain time.
                for sp in frozen:
                    stage.analysis.supplemental.pattern_displacements.append(
                        PatternDisplacementInput(sp.node, sp.dof, -1, 0.0)
                    )
            elif stage.analysis.tcl_static_plain_handler:
                stage.pattern.sp_constraints.extend(frozen.copy())
            else:
                raise Error("unsupported constraint handler for frozen Plain pattern SPs")
    if reference_index >= 0:
        _add_supplemental_plain(
            self, stage, self.input.pattern, self.input.loads, self.input.element_loads
        )
    for index in range(len(self.patterns_state.earlier_plain)):
        if index != reference_index:
            ref plain = self.patterns_state.earlier_plain[index]
            _add_supplemental_plain(self, stage, plain.pattern, plain.loads, plain.element_loads)


def _add_supplemental_plain(
    self: CaseBuilder,
    mut stage: StageInput,
    pattern: PatternInput,
    nodal: List[NodalLoadInput],
    elements: List[ElementLoadInput],
) raises:
    if len(pattern.sp_constraints) > 0:
        if (
            self.analysis_state.transient_analysis
            and stage.analysis.constraints == "Transformation"
        ):
            _add_pattern_displacements(pattern, stage.analysis.supplemental.pattern_displacements)
        elif stage.analysis.tcl_static_plain_handler:
            stage.pattern.sp_constraints.extend(pattern.sp_constraints.copy())
        else:
            raise Error("SP constraints in multiple patterns require Tcl Static with Plain")
    var series = self.patterns_state.series[pattern.time_series].input
    if series.type_tag == TimeSeriesTypeTag.Constant:
        var factor = series.factor * series.pattern_scale
        for entry in nodal:
            var load = entry
            load.value = factor * load.value
            stage.constant_loads.append(load)
        if series.pattern_scale == 1.0:
            for entry in elements:
                var load = entry
                load.wy *= factor
                load.wz *= factor
                load.wx *= factor
                for i in range(load.thermal.count):
                    load.thermal.temperatures[i] *= factor
                stage.constant_element_loads.append(load)
        else:
            append_scaled_element_loads(stage.constant_element_loads, elements, factor)
    elif pattern.time_series == stage.pattern.time_series:
        for load in nodal:
            stage.loads.append(load)
        for load in elements:
            stage.element_loads.append(load)
    else:
        stage.additional_plain_patterns.append(
            PlainPatternInput(pattern.time_series, nodal.copy(), elements.copy())
        )


def add_uniform_excitation(
    mut self: CaseBuilder,
    tag: Int,
    direction: Int,
    series: Int,
    velocity: Float64,
    factor: Float64 = 1.0,
) raises:
    require_builder(
        tag >= 0
        and tag not in self.patterns_state.pattern_tags
        and series in self.patterns_state.series
        and 1
        <= direction
        <= min(self.dofs, self.dimension * (self.dimension - 1) // 2 + self.dimension)
    )
    var coupled = has_coupled_soil(self)
    if self.input.pattern.has_pattern and self.input.pattern.type_tag == PatternTypeTag.Plain:
        var series = self.patterns_state.series[self.input.pattern.time_series].input
        require_builder(len(self.input.pattern.sp_constraints) == 0)
        if coupled:
            require_builder(
                len(self.input.loads) == 0 or series.type_tag == TimeSeriesTypeTag.Constant
            )
            for i in range(len(self.input.loads)):
                self.input.loads[i].value *= series.factor * series.pattern_scale
            self.input.element_loads.clear()
        else:
            self.patterns_state.earlier_plain.append(
                PlainDefinition(
                    self.patterns_state.active_plain_tag,
                    self.input.pattern,
                    self.input.loads.copy(),
                    self.input.element_loads.copy(),
                )
            )
            self.input.loads.clear()
            self.input.element_loads.clear()
        self.input.pattern = PatternInput()
        self.patterns_state.active_plain_tag = -1
    elif self.input.pattern.has_pattern:
        require_builder(self.input.pattern.type_tag == PatternTypeTag.UniformExcitation)
    self.patterns_state.pattern_tags.append(tag)
    self.input.pattern.has_pattern = True
    self.patterns_state.excitation_series[tag] = series
    self.patterns_state.excitation_directions[tag] = direction
    self.patterns_state.excitation_factors[tag] = factor
    self.input.pattern.type = "UniformExcitation"
    self.input.pattern.type_tag = PatternTypeTag.UniformExcitation
    self.input.pattern.excitations.append(
        UniformExcitationInput(direction, series, velocity, factor)
    )


def _add_pattern_displacements(
    pattern: PatternInput, mut displacements: List[PatternDisplacementInput]
):
    for sp in pattern.sp_constraints:
        displacements.append(
            PatternDisplacementInput(sp.node, sp.dof, pattern.time_series, sp.value)
        )


def has_coupled_soil(self: CaseBuilder) -> Bool:
    for element in self.input.elements:
        if element.type in ["quadUP", "9_4_QuadUP", "SSPbrickUP"]:
            return True
    return False


def remove_plain_pattern(mut self: CaseBuilder, tag: Int) raises:
    if self.patterns_state.has_support_pattern:
        raise Error("unsupported remove loadPattern with MultipleSupport")
    if self.input.pattern.type_tag == PatternTypeTag.UniformExcitation:
        raise Error("unsupported remove loadPattern on UniformExcitation")
    self.patterns_state.removed_pattern = True
    if tag in self.patterns_state.frozen_plain_sps:
        _ = self.patterns_state.frozen_plain_sps.pop(tag)
    if tag in self.patterns_state.load_queries:
        _ = self.patterns_state.load_queries.pop(tag)
    for i in range(len(self.patterns_state.pattern_tags)):
        if self.patterns_state.pattern_tags[i] == tag:
            _ = self.patterns_state.pattern_tags.pop(i)
            break
    if tag == self.patterns_state.active_plain_tag and self.input.pattern.has_pattern:
        self.input.pattern = PatternInput()
        self.input.loads.clear()
        self.input.element_loads.clear()
        self.patterns_state.active_plain_tag = -1
        if len(self.patterns_state.earlier_plain) > 0:
            var prior = self.patterns_state.earlier_plain.pop()
            self.patterns_state.active_plain_tag = prior.tag
            self.input.pattern = prior.pattern
            self.input.loads = prior.loads.copy()
            self.input.element_loads = prior.element_loads.copy()
        self.patterns_state.removed_pattern = True
        return
    for i in range(len(self.patterns_state.earlier_plain)):
        if self.patterns_state.earlier_plain[i].tag == tag:
            _ = self.patterns_state.earlier_plain.pop(i)
            self.patterns_state.removed_pattern = True
            return


def begin_multiple_support(mut self: CaseBuilder, tag: Int) raises:
    require_builder(tag not in self.patterns_state.pattern_tags)
    if not has_coupled_soil(self):
        require_builder(not self.patterns_state.has_support_pattern)
        self.patterns_state.has_support_pattern = True
    self.patterns_state.active_support = True
    self.patterns_state.pressure_motions.clear()
    self.patterns_state.pattern_tags.append(tag)


def end_pattern(mut self: CaseBuilder):
    if self.patterns_state.active_support:
        self.patterns_state.active_support = False
        if not self.input.pattern.has_pattern and not has_coupled_soil(self):
            self.patterns_state.removed_pattern = True


def add_ground_motion(
    mut self: CaseBuilder, id: Int, var motion: SupportMotionInput, dt: Float64
) raises:
    require_builder(self.patterns_state.active_support)
    for tag in [motion.time_series, motion.velocity_series, motion.acceleration_series]:
        if tag >= 0:
            require_builder(tag in self.patterns_state.series)
    if has_coupled_soil(self):
        require_builder(
            motion.time_series < 0
            and motion.velocity_series >= 0
            and motion.acceleration_series < 0
        )
        var series = self.patterns_state.series[motion.velocity_series].input
        require_builder(series.type_tag == TimeSeriesTypeTag.Constant)
        var value = series.factor
        var displacement = motion.factor * (0.5 * dt * value) if dt > 0.0 else 0.0
        var acceleration = motion.factor * (2.0 * value / dt) if dt > 0.0 else 0.0
        self.patterns_state.pressure_motions[id] = (
            motion.factor * value,
            displacement,
            acceleration,
        )
        return
    if motion.velocity_series < 0 and motion.acceleration_series >= 0:
        motion.velocity_series = _sample_motion(self, motion.acceleration_series, dt, False)
    if motion.time_series < 0 and motion.velocity_series >= 0:
        motion.time_series = _sample_motion(self, motion.velocity_series, dt, False)
    if motion.velocity_series < 0 and motion.time_series >= 0:
        motion.velocity_series = _sample_motion(self, motion.time_series, dt, True)
    if motion.acceleration_series < 0 and motion.velocity_series >= 0:
        motion.acceleration_series = _sample_motion(self, motion.velocity_series, dt, True)
    self.patterns_state.ground_motions[id] = motion


def impose_ground_motion(mut self: CaseBuilder, node: Int, dof: Int, tag: Int) raises:
    if has_coupled_soil(self):
        require_builder(
            self.patterns_state.active_support
            and node in self.nodes
            and dof == self.dimension + 1
            and self.nodes[node].ndf == dof
            and tag in self.patterns_state.pressure_motions
        )
        var (velocity, displacement, acceleration) = self.patterns_state.pressure_motions[tag]
        var pressure = PrescribedPressureInput(node, dof, velocity, displacement, acceleration)
        for i in range(len(self.analysis_state.prescribed_pressures)):
            ref prior = self.analysis_state.prescribed_pressures[i]
            if prior.node == node and prior.dof == dof:
                prior = pressure
                return
        self.analysis_state.prescribed_pressures.append(pressure)
        return
    require_builder(
        self.patterns_state.active_support
        and node in self.nodes
        and tag in self.patterns_state.ground_motions
    )
    require_builder(1 <= dof <= self.nodes[node].ndf)
    var motion = self.patterns_state.ground_motions[tag]
    motion.node = node
    motion.dof = dof
    if not self.patterns_state.first_late_imposed_motion and (
        self.analysis_state.eigen_initialized_transient
        or self.analysis_state.transient_handler_initialized
    ):
        self.patterns_state.first_late_imposed_motion = len(self.patterns_state.imposed_motions)
    self.patterns_state.imposed_motions.append(motion)


def motion_time_increment(self: CaseBuilder, tag: Int) raises -> Float64:
    ref series = self.patterns_state.series[tag]
    if series.input.type_tag == TimeSeriesTypeTag.Path:
        if not series.times:
            return series.input.dt
        ref times = series.times.value()
        for i in range(1, len(times)):
            if times[i] >= 0.0 or i == len(times) - 1:
                return times[i] - times[i - 1]
        return 1.0
    var (_, duration) = series.input.waveform_interval()
    if series.input.type_tag in [
        TimeSeriesTypeTag.Trig,
        TimeSeriesTypeTag.Rectangular,
        TimeSeriesTypeTag.Triangle,
        TimeSeriesTypeTag.Pulse,
        TimeSeriesTypeTag.Ramp,
        TimeSeriesTypeTag.MPAcc,
    ]:
        return duration
    return 1.0


def uniform_acceleration_series(
    mut self: CaseBuilder,
    motion: SupportMotionInput,
    dt: Float64,
    simpson: Bool,
) raises -> Int:
    if motion.acceleration_series >= 0:
        return motion.acceleration_series
    var velocity = motion.velocity_series
    if velocity < 0:
        velocity = _sample_motion(self, motion.time_series, dt, True, simpson)
    if velocity >= 0:
        var accel = _sample_motion(self, velocity, dt, True, simpson)
        if accel >= 0:
            return accel
    var zero = TimeSeriesInput()
    zero.tag = next_series_tag(self)
    zero.type_tag = TimeSeriesTypeTag.Constant
    zero.factor = 0.0
    add_series(self, zero, [], generated=True)
    return zero.tag


def _sample_motion(
    mut self: CaseBuilder,
    tag: Int,
    dt: Float64,
    differentiate: Bool,
    simpson: Bool = False,
) raises -> Int:
    if dt <= 0.0:
        return -1
    var values: List[Float64] = []
    var times: List[Float64] = []
    ref source = self.patterns_state.series[tag]
    var series = source.input
    var (start, duration) = series.waveform_interval()
    if series.type_tag == TimeSeriesTypeTag.Path:
        series.values_count = len(source.values)
        if series.values_count == 0:
            return -1
        if source.times:
            times = source.times.value().copy()
            series.time_count = len(times)
            series.has_dt = False
            duration = times[series.time_count - 1]
        else:
            require_builder(series.dt > 0.0)
            start = series.start_time
            duration = Float64(series.values_count) * series.dt
    var samples = duration / dt + 1.0
    require_builder(samples <= 10000000.0)
    var time = start
    var previous = 0.0
    var penultimate = 0.0
    var previous_derivative = 0.0
    var total = 0.0
    for _ in range(Int(samples)):
        var current = eval_time_series_input(series, time, source.values, times)
        if differentiate and simpson:
            var derivative = 3.0 * (current - penultimate) / dt - previous_derivative - 4.0 * total
            previous_derivative = total
            penultimate = previous
            total = derivative
        elif differentiate:
            total = 2.0 * (current - previous) / dt - total
        else:
            total += 0.5 * dt * (previous + current)
        values.append(total)
        previous = current
        time += dt
    if len(values) == 0:
        return -1
    var generated = TimeSeriesInput()
    generated.tag = next_series_tag(self)
    generated.type_tag = TimeSeriesTypeTag.Path
    generated.has_dt = True
    generated.dt = dt
    generated.start_time = start
    generated.use_last = True
    add_series(self, generated, values^, generated=True)
    return generated.tag
