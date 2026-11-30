from solver.time_series import TimeSeriesInput
from tag_types import TimeSeriesTypeTag
from engine_api.case_builder import CaseBuilder, require_builder


def add_linear_series(mut self: CaseBuilder, tag: Int) raises:
    require_builder(self.patterns_state.series < 0 and tag >= 0 and self.analysis_state.steps == 0)
    var series = TimeSeriesInput()
    series.tag = tag
    series.type_tag = TimeSeriesTypeTag.Linear
    self.input.time_series.append(series)
    self.patterns_state.series = tag


def add_plain_pattern(mut self: CaseBuilder, tag: Int, series: Int) raises:
    require_builder(
        tag >= 0
        and self.patterns_state.series >= 0
        and series == self.patterns_state.series
        and not self.input.pattern.has_pattern
        and self.analysis_state.steps == 0
    )
    self.input.pattern.has_pattern = True
    self.input.pattern.has_time_series = True
    self.input.pattern.time_series = series
