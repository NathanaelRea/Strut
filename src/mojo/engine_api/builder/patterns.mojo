from solver.time_series import TimeSeriesInput
from tag_types import PatternTypeTag, TimeSeriesTypeTag
from engine_api.case_builder import CaseBuilder, require_builder
from engine_api.builder.patterns_state import PlainDefinition, SeriesDefinition
from solver.run_case.input_types import (
    PatternInput,
    PlainPatternInput,
    StageInput,
    UniformExcitationInput,
)


def add_series(
    mut self: CaseBuilder,
    series: TimeSeriesInput,
    var values: List[Float64] = [],
    var times: Optional[List[Float64]] = None,
) raises:
    require_builder(
        series.tag >= 0
        and (self.analysis_state.steps == 0 or Bool(self.analysis_state.start_time))
        and series.tag not in self.patterns_state.series
    )
    self.patterns_state.series[series.tag] = SeriesDefinition(series, values^, times^)
    self.patterns_state.tags.append(series.tag)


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
    require_builder(self.analysis_state.steps == 0 or Bool(self.analysis_state.start_time))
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
        and (self.analysis_state.steps == 0 or Bool(self.analysis_state.start_time))
    )
    if self.input.pattern.has_pattern:
        if self.input.pattern.type_tag != PatternTypeTag.UniformExcitation:
            raise Error("unsupported UniformExcitation combined with Plain patterns")
        if self.dimension != 3 or self.dofs != 6:
            raise Error("unsupported concurrent UniformExcitation outside 3D frames")
    self.patterns_state.pattern_tags.append(tag)
    self.input.pattern.has_pattern = True
    self.input.pattern.type = "UniformExcitation"
    self.input.pattern.type_tag = PatternTypeTag.UniformExcitation
    self.input.pattern.excitations.append(UniformExcitationInput(direction, series, velocity))


def remove_plain_pattern(mut self: CaseBuilder, tag: Int) raises:
    if self.input.pattern.type_tag == PatternTypeTag.UniformExcitation:
        raise Error("unsupported remove loadPattern on UniformExcitation")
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
