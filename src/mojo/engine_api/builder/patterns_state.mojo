from solver.run_case.input_types import SupportMotionInput
from solver.time_series import TimeSeriesInput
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


struct PatternsState:
    var series: Dict[Int, SeriesDefinition]
    var tags: List[Int]
    var pattern_tags: List[Int]
    var active_support: Bool
    var has_support_pattern: Bool
    var ground_motions: Dict[Int, SupportMotionInput]
    var pressure_motions: Dict[Int, Tuple[Float64, Float64, Float64]]
    var imposed_motions: List[SupportMotionInput]
    var active_plain_tag: Int
    var removed_pattern: Bool
    var earlier_plain: List[PlainDefinition]

    def __init__(out self):
        self.series = {}
        self.tags = []
        self.pattern_tags = []
        self.active_support = False
        self.has_support_pattern = False
        self.ground_motions = {}
        self.pressure_motions = {}
        self.imposed_motions = []
        self.active_plain_tag = -1
        self.removed_pattern = False
        self.earlier_plain = []


@fieldwise_init
struct PlainDefinition(Movable):
    var tag: Int
    var pattern: PatternInput
    var loads: List[NodalLoadInput]
    var element_loads: List[ElementLoadInput]
