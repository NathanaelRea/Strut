from engine_api.case_builder import CaseBuilder
from engine_api.builder.patterns import add_plain_pattern, begin_multiple_support
from engine_api.builder.patterns import end_pattern as end_builder_pattern
from engine_api.builder.sections import add_section
from solver.run_case.input_types import SectionInput
from .args import require


@fieldwise_init
struct SectionContext:
    var active_tag: Optional[Int]

    def __init__(out self):
        self.active_tag = None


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

    def __init__(out self, scoped_patterns: Bool = False):
        self.in_pattern = False
        self.scoped_patterns = scoped_patterns
        self.section = SectionContext()

    def check_pattern_scope(self) raises:
        require(not self.in_pattern or not self.scoped_patterns, "nested pattern")

    def begin_plain_pattern(mut self, mut builder: CaseBuilder, tag: Int, series: Int) raises:
        self.check_pattern_scope()
        add_plain_pattern(builder, tag, series)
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
