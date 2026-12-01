from std.collections import List
from std.memory import Pointer
from std.testing import assert_equal

from solver.assembly.frame_mass import FrameMass
from solver.run_case.analysis_context import AnalysisModel
from solver.run_case.input_types import UniformExcitationInput, ElementInput, ElementLoadInput
from solver.run_case.load_state import PlainPatternLoads, StageLoads, fold_pattern_into_constant
from solver.time_series import TimeSeriesInput
from tag_types import ElementLoadTypeTag, ElementTypeTag, PatternTypeTag, TimeSeriesTypeTag


def main() raises:
    var model = AnalysisModel()
    var series = TimeSeriesInput()
    series.type_tag = TimeSeriesTypeTag.Linear
    model.time_series.append(series)
    series.type_tag = TimeSeriesTypeTag.Constant
    series.factor = 3.0
    model.time_series.append(series)

    var beam = ElementInput()
    beam.type_tag = ElementTypeTag.CatenaryCable
    var elements: List[ElementInput] = []
    elements.append(beam^)
    var element_index: List[Int] = [-1, 0]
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
    var plain = StageLoads(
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
    var factor = plain.plain_factor(time)
    plain.plain_nodal_at(time, factor, active)
    assert_equal(active[0], 17.0)
    assert_equal(active[1], 9.0)

    var at_time = plain.elements_at(time, factor, elements, element_index, 2, 3)
    assert_equal(len(at_time.element_loads), 2)
    assert_equal(at_time.element_loads[0].wy, 8.0)
    assert_equal(at_time.element_loads[1].wy, 12.0)
    assert_equal(at_time.elem_load_pool[1], 1)

    var frozen = plain.constant_nodal.copy()
    var frozen_elements: List[ElementLoadInput] = []
    fold_pattern_into_constant(
        plain.pattern_type,
        plain.pattern_nodal,
        plain.pattern_elements,
        plain.extra_plain,
        factor,
        time,
        model,
        frozen,
        frozen_elements,
    )
    var loads = StageLoads(
        Pointer(to=model).as_imm(),
        "Plain",
        PatternTypeTag.Plain,
        -1,
        [],
        frozen_elements^,
        [],
        frozen^,
        [0.0, 0.0],
        [],
    )
    loads.plain_nodal_at(9.0, loads.plain_factor(9.0), active)
    assert_equal(active[0], 17.0)
    assert_equal(active[1], 9.0)

    var after_fold = loads.elements_at(9.0, 1.0, elements, element_index, 2, 3)
    assert_equal(after_fold.element_loads[0].wy, 8.0)
    assert_equal(after_fold.element_loads[1].wy, 12.0)

    loads = StageLoads(
        Pointer(to=model).as_imm(),
        "UniformExcitation",
        PatternTypeTag.UniformExcitation,
        -1,
        [UniformExcitationInput(1, 0, 0.0)],
        loads.constant_elements.copy(),
        [],
        loads.constant_nodal.copy(),
        [1.0, 1.0],
        [],
    )
    var frame_masses: List[FrameMass] = []
    loads.prepare_excitation(False, active)
    loads.add_excitation_at(2.0, [3.0, 2.0], 2, False, [], [], [], active, frame_masses)
    assert_equal(active[0], 11.0)
    assert_equal(active[1], 9.0)
    loads.prepare_excitation(True, active)
    loads.add_excitation_at(2.0, [3.0, 2.0], 2, False, [], [], [], active, frame_masses)
    assert_equal(active[0], 12.0)
    assert_equal(active[1], 10.0)
