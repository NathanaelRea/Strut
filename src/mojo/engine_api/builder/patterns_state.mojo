from solver.run_case.input_types import SupportMotionInput
from solver.time_series import TimeSeriesInput, eval_time_series_input
from sections.thermal_profile2d import ThermalProfile2d, ThermalShellHistory
from solver.run_case.input_types import ElementLoadInput, NodalLoadInput, PatternInput


struct SeriesDefinition(Movable):
    var generated: Bool
    var input: TimeSeriesInput
    var values: List[Float64]
    var times: Optional[List[Float64]]

    def __init__(
        out self,
        input: TimeSeriesInput,
        generated: Bool,
        var values: List[Float64],
        var times: Optional[List[Float64]],
    ):
        self.generated = generated
        self.input = input
        self.values = values^
        self.times = times^

    def factor_at(self, time: Float64) raises -> Float64:
        var input = self.input
        input.values_count = len(self.values)
        var times: List[Float64] = []
        if self.times:
            times = self.times.value().copy()
            input.time_count = len(times)
        return eval_time_series_input(input, time, self.values, times)


@fieldwise_init
struct ThermalLoadQuery(ImplicitlyCopyable):
    var data_offset: Int
    var profile: ThermalProfile2d
    var history: Optional[ThermalShellHistory]


@fieldwise_init
struct PatternLoadQueries(Copyable, Movable):
    var node_tags: List[Int]
    var nodal_load_tags: List[Int]
    var node_data: List[Float64]
    var element_loads: List[Tuple[Int, Int]]  # (element tag, OpenSees load class tag)
    var element_data_offsets: List[Int]
    var element_data: List[Float64]
    var thermal_loads: List[ThermalLoadQuery]
    var time_series: Int
    var applied_factor: Float64
    var frozen: Bool

    def __init__(out self, time_series: Int):
        self.node_tags = []
        self.nodal_load_tags = []
        self.node_data = []
        self.element_loads = []
        self.element_data_offsets = []
        self.element_data = []
        self.thermal_loads = []
        self.time_series = time_series
        self.applied_factor = 0.0
        self.frozen = False


struct PatternsState:
    var series: Dict[Int, SeriesDefinition]
    var tags: List[Int]
    var pattern_tags: List[Int]
    var excitation_series: Dict[Int, Int]
    var excitation_directions: Dict[Int, Int]
    var excitation_factors: Dict[Int, Float64]
    var frozen_excitations: Dict[Int, Float64]
    var applied_nodal_loads: Dict[Tuple[Int, Int], Float64]
    var last_application_time: Float64
    var load_queries: Dict[Int, PatternLoadQueries]
    var active_support: Bool
    var has_support_pattern: Bool
    var ground_motions: Dict[Int, SupportMotionInput]
    var pressure_motions: Dict[Int, Tuple[Float64, Float64, Float64]]
    var imposed_motions: List[SupportMotionInput]
    var active_plain_tag: Int
    var next_nodal_load_tag: Int
    var removed_pattern: Bool
    var earlier_plain: List[PlainDefinition]
    var frozen_plain_sps: Dict[Int, List[NodalLoadInput]]

    def __init__(out self):
        self.series = {}
        self.tags = []
        self.pattern_tags = []
        self.excitation_series = {}
        self.excitation_directions = {}
        self.excitation_factors = {}
        self.frozen_excitations = {}
        self.applied_nodal_loads = {}
        self.last_application_time = 0.0
        self.load_queries = {}
        self.active_support = False
        self.has_support_pattern = False
        self.ground_motions = {}
        self.pressure_motions = {}
        self.imposed_motions = []
        self.active_plain_tag = -1
        self.next_nodal_load_tag = 0
        self.removed_pattern = False
        self.earlier_plain = []
        self.frozen_plain_sps = {}


@fieldwise_init
struct PlainDefinition(Movable):
    var tag: Int
    var pattern: PatternInput
    var loads: List[NodalLoadInput]
    var element_loads: List[ElementLoadInput]
