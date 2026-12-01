from solver.time_series import TimeSeriesInput, eval_time_series_input, find_time_series_input
from tag_types import PatternTypeTag, TimeSeriesTypeTag
from engine_api.case_builder import CaseBuilder, require_builder
from engine_api.builder.patterns_state import PlainDefinition, SeriesDefinition
from solver.run_case.input_types import (
    PatternInput,
    PlainPatternInput,
    PrescribedPressureInput,
    StageInput,
    SupportMotionInput,
    UniformExcitationInput,
)


def add_series(
    mut self: CaseBuilder,
    series: TimeSeriesInput,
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
    else:
        self.patterns_state.tags.append(tag)
    self.patterns_state.series[tag] = SeriesDefinition(series, generated, values^, times^)


def _retag_pattern(mut pattern: PatternInput, old: Int, new: Int):
    if pattern.time_series == old:
        pattern.time_series = new
    if len(pattern.excitations) == 1 and pattern.excitations[0].accel == old:
        pattern.excitations[0].accel = new


def _retag_motion(mut motion: SupportMotionInput, old: Int, new: Int):
    if motion.time_series == old:
        motion.time_series = new
    if motion.velocity_series == old:
        motion.velocity_series = new
    if motion.acceleration_series == old:
        motion.acceleration_series = new


def _retag_generated_series(mut self: CaseBuilder, old: Int, new: Int) raises:
    _retag_pattern(self.input.pattern, old, new)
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
        for j in range(len(stage.analysis.supplemental.support_motions)):
            _retag_motion(stage.analysis.supplemental.support_motions[j], old, new)


def next_series_tag(self: CaseBuilder) -> Int:
    if len(self.patterns_state.tags) == 0:
        return 1
    var largest = self.patterns_state.tags[0]
    for tag in self.patterns_state.tags:
        largest = max(largest, tag)
    return largest + 1


def add_plain_pattern(mut self: CaseBuilder, tag: Int, series: Int) raises:
    require_builder(tag >= 0 and series in self.patterns_state.series)
    require_builder(tag not in self.patterns_state.pattern_tags)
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
    self.input.pattern = PatternInput()
    self.input.loads.clear()
    self.input.element_loads.clear()
    self.input.pattern.has_pattern = True
    self.input.pattern.has_time_series = True
    self.input.pattern.time_series = series
    self.patterns_state.active_plain_tag = tag


def finish_series(mut self: CaseBuilder) raises:
    sort(self.patterns_state.tags)
    for tag in self.patterns_state.tags:
        ref definition = self.patterns_state.series[tag]
        var series = definition.input
        if series.type_tag == TimeSeriesTypeTag.Path:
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


def stage_plain_patterns(self: CaseBuilder, mut stage: StageInput) raises:
    stage.pattern = self.input.pattern
    if self.patterns_state.removed_pattern and not stage.pattern.has_pattern:
        stage.pattern.has_pattern = True
        stage.pattern.type = "None"
        stage.pattern.type_tag = PatternTypeTag.`None`
    stage.loads = self.input.loads.copy()
    stage.element_loads = self.input.element_loads.copy()
    for index in range(len(self.patterns_state.earlier_plain)):
        ref plain = self.patterns_state.earlier_plain[index]
        require_builder(len(plain.pattern.sp_constraints) == 0)
        var series = self.patterns_state.series[plain.pattern.time_series].input
        if series.type_tag == TimeSeriesTypeTag.Constant:
            for entry in plain.loads:
                var load = entry
                load.value = series.factor * load.value
                stage.constant_loads.append(load)
            for entry in plain.element_loads:
                var load = entry
                load.wy = series.factor * load.wy
                load.wz = series.factor * load.wz
                load.wx = series.factor * load.wx
                for i in range(load.thermal.count):
                    load.thermal.temperatures[i] *= series.factor
                stage.constant_element_loads.append(load)
        elif plain.pattern.time_series == stage.pattern.time_series:
            for load in plain.loads:
                stage.loads.append(load)
            for load in plain.element_loads:
                stage.element_loads.append(load)
        else:
            stage.additional_plain_patterns.append(
                PlainPatternInput(
                    plain.pattern.time_series, plain.loads.copy(), plain.element_loads.copy()
                )
            )


def add_uniform_excitation(
    mut self: CaseBuilder, tag: Int, direction: Int, series: Int, velocity: Float64
) raises:
    require_builder(
        tag >= 0
        and tag not in self.patterns_state.pattern_tags
        and series in self.patterns_state.series
        and 1 <= direction <= self.dofs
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
                self.input.loads[i].value *= series.factor
            self.input.element_loads.clear()
        else:
            if series.type_tag == TimeSeriesTypeTag.Constant:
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
        if not coupled and self.dimension != 3:
            raise Error("unsupported concurrent UniformExcitation outside 3D and coupled soil")
    self.patterns_state.pattern_tags.append(tag)
    self.input.pattern.has_pattern = True
    self.input.pattern.type = "UniformExcitation"
    self.input.pattern.type_tag = PatternTypeTag.UniformExcitation
    self.input.pattern.excitations.append(UniformExcitationInput(direction, series, velocity))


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
        require_builder(
            (self.analysis_state.steps == 0 or self.analysis_state.eigen_initialized_transient)
            and not self.patterns_state.has_support_pattern
        )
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
    self.patterns_state.imposed_motions.append(motion)


def _sample_motion(mut self: CaseBuilder, tag: Int, dt: Float64, differentiate: Bool) raises -> Int:
    if dt <= 0.0:
        return -1
    var start = 0.0
    var duration = 0.0
    var values: List[Float64] = []
    var times: List[Float64] = []
    ref source = self.patterns_state.series[tag]
    var series = source.input
    if series.type_tag == TimeSeriesTypeTag.Trig:
        start = series.t_start
        duration = series.t_finish - start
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
    var total = 0.0
    for _ in range(Int(samples)):
        var current = eval_time_series_input(series, time, source.values, times)
        if differentiate:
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
