from std.collections import List
from std.memory import Pointer
from std.testing import assert_equal

from solver.assembly.frame_mass import FrameMass
from solver.run_case.analysis_context import AnalysisModel
from solver.run_case.input_types import (
    UniformExcitationInput,
    ElementInput,
    ElementLoadInput,
    NodalLoadInput,
    StageInput,
)
from solver.run_case.load_state import PlainPatternLoads, StageLoads
from solver.time_series import TimeSeriesInput
from tag_types import ElementLoadTypeTag, ElementTypeTag, PatternTypeTag, TimeSeriesTypeTag


def main() raises:
    var model = AnalysisModel()
    model.total_dofs = 2
    model.assembly.ndm = 2
    model.assembly.ndf = 2
    model.assembly.id_to_index = [-1, 0]
    model.assembly.elem_id_to_index = [-1, 0]
    var series = TimeSeriesInput()
    series.tag = 10
    series.type_tag = TimeSeriesTypeTag.Linear
    model.time_series.append(series)
    series.tag = 20
    series.type_tag = TimeSeriesTypeTag.Constant
    series.factor = 3.0
    model.time_series.append(series)

    var beam = ElementInput()
    beam.type_tag = ElementTypeTag.CatenaryCable
    model.assembly.typed_elements.append(beam^)
    var element_load = ElementLoadInput(
        1,
        "beamUniform",
        ElementLoadTypeTag.BeamUniform,
        4.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    var extra: List[PlainPatternLoads] = []
    extra.append(PlainPatternLoads(1, [4.0, -1.0], [element_load]))
    var loads = StageLoads(
        Pointer(to=model).as_imm(),
        "Plain",
        PatternTypeTag.Plain,
        0,
        [],
        [],
        [element_load],
        [1.0, 2.0],
        [2.0, 5.0],
        extra^,
    )
    var active: List[Float64] = [0.0, 0.0]
    var time: Float64 = 2.0
    var factor = loads.plain_factor(time)
    loads.plain_nodal_at(time, factor, active)
    assert_equal(active[0], 17.0)
    assert_equal(active[1], 9.0)

    var at_time = loads.elements_at(time, factor)
    assert_equal(len(at_time.element_loads), 2)
    assert_equal(at_time.element_loads[0].wy, 8.0)
    assert_equal(at_time.element_loads[1].wy, 12.0)
    assert_equal(at_time.elem_load_pool[1], 1)

    loads.fold(factor, time)
    loads.plain_nodal_at(9.0, loads.plain_factor(9.0), active)
    assert_equal(active[0], 17.0)
    assert_equal(active[1], 9.0)
    var after_fold = loads.elements_at(9.0, 1.0)
    assert_equal(after_fold.element_loads[0].wy, 8.0)
    assert_equal(after_fold.element_loads[1].wy, 12.0)

    var stage = StageInput()
    stage.pattern.has_pattern = True
    stage.pattern.type_tag = PatternTypeTag.Plain
    stage.pattern.has_time_series = True
    stage.pattern.time_series = 20
    stage.loads = [NodalLoadInput(1, 2, 2.0)]
    stage.element_loads = [element_load]
    loads.replace_pattern(stage, False, False, False)
    var new_factor = loads.plain_factor(9.0)
    loads.plain_nodal_at(9.0, new_factor, active)
    assert_equal(active[0], 17.0)
    assert_equal(active[1], 15.0)
    assert_equal(loads.elements_at(9.0, new_factor).element_loads[2].wy, 12.0)

    stage.loads.clear()
    stage.element_loads.clear()
    loads.replace_pattern(stage, True, False, False)
    assert_equal(loads.pattern_nodal[1], 2.0)
    assert_equal(len(loads.pattern_elements), 1)
    loads.replace_pattern(stage, False, False, False)
    assert_equal(loads.pattern_nodal[1], 0.0)
    assert_equal(len(loads.pattern_elements), 0)

    stage.pattern.type_tag = PatternTypeTag.UniformExcitation
    stage.pattern.excitations = [UniformExcitationInput(1, 10, 0.0, 1.0)]
    stage.loads = [NodalLoadInput(1, 1, 1.0), NodalLoadInput(1, 2, 1.0)]
    loads.replace_pattern(stage, False, False, True)
    var frame_masses: List[FrameMass] = []
    loads.prepare_excitation(False, active)
    loads.add_excitation_at(2.0, [3.0, 2.0], 2, False, [], [], [], active, frame_masses)
    assert_equal(active[0], 11.0)
    assert_equal(active[1], 9.0)
    loads.prepare_excitation(True, active)
    loads.add_excitation_at(2.0, [3.0, 2.0], 2, False, [], [], [], active, frame_masses)
    assert_equal(active[0], 12.0)
    assert_equal(active[1], 10.0)
