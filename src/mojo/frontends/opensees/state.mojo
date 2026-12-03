from std.memory import ArcPointer
from std.collections import Set
from sections.orbison_yield_section import OrbisonEvolution, OrbisonSurface, PlasticStiffnessPoint
from engine_api.case_builder import CaseBuilder
from engine_api.builder.patterns import add_plain_pattern, begin_multiple_support
from engine_api.builder.patterns import end_pattern as end_builder_pattern
from engine_api.builder.sections import add_section
from solver.run_case.input_types import SectionInput
from .args import require
from materials.uniaxial.tester import UniaxialTester, uniaxial_tester_commands
from sections.tester import tester_commands
from sections.tester import SectionTester


@fieldwise_init
struct SectionContext:
    var active_tag: Optional[Int]
    var yield_evolution: Dict[Int, OrbisonEvolution]
    var yield_surfaces: Dict[Int, OrbisonSurface]
    var linear_cycles: Set[Int]
    var plastic_curves: Dict[Int, ArcPointer[List[PlasticStiffnessPoint]]]

    def __init__(out self):
        self.active_tag = None
        self.yield_evolution = {}
        self.yield_surfaces = {}
        self.plastic_curves = {}
        self.linear_cycles = Set[Int]()


def begin_fiber_section(
    mut builder: CaseBuilder, mut context: SectionContext, var section: SectionInput
) raises:
    require(section.type in ["FiberSection2d", "FiberSection3d"], "Fiber section type")
    var tag = section.id
    add_section(builder, section^)
    context.active_tag = tag


def end_fiber_section(mut context: SectionContext):
    context.active_tag = None


struct CommandState:
    var in_pattern: Bool
    var scoped_patterns: Bool
    var section: SectionContext
    var section_tester: SectionTester
    var uniaxial_tester: UniaxialTester

    def __init__(out self, scoped_patterns: Bool = False):
        self.in_pattern = False
        self.scoped_patterns = scoped_patterns
        self.section = SectionContext()
        self.section_tester = SectionTester()
        self.uniaxial_tester = UniaxialTester()

    def tester_mode(self) -> Int:
        return 1 if self.section_tester.enabled else 2 if self.uniaxial_tester.enabled else 0

    @staticmethod
    def commands_for_tester(mode: Int) -> List[String]:
        if mode == 1:
            return tester_commands()
        if mode == 2:
            return uniaxial_tester_commands()
        return []

    def check_pattern_scope(self) raises:
        require(not self.in_pattern or not self.scoped_patterns, "nested pattern")

    def begin_plain_pattern(
        mut self, mut builder: CaseBuilder, tag: Int, series: Int, factor: Float64 = 1.0
    ) raises:
        self.check_pattern_scope()
        add_plain_pattern(builder, tag, series, factor)
        if self.in_pattern:
            end_builder_pattern(builder)
        self.in_pattern = True

    def begin_support_pattern(mut self, mut builder: CaseBuilder, tag: Int) raises:
        self.check_pattern_scope()
        begin_multiple_support(builder, tag)
        self.in_pattern = True

    def end_pattern(mut self, mut builder: CaseBuilder):
        end_builder_pattern(builder)
        self.in_pattern = False
