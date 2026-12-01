from std.collections import Set
from engine_api.builder.elements_state import ElementsState
from engine_api.builder.materials_state import MaterialsState
from engine_api.builder.patterns_state import PatternsState
from engine_api.builder.analysis_state import AnalysisState
from engine_api.builder.transforms import TransformInput
from solver.run_case.input_types import CaseInput, NodeInput


struct CaseBuilder:
    var input: CaseInput
    var elements_state: ElementsState
    var materials_state: MaterialsState
    var patterns_state: PatternsState
    var analysis_state: AnalysisState
    var dimension: Int
    var nodes: Dict[Int, NodeInput]
    var transforms: Dict[Int, TransformInput]
    var integrated_section_tags: Set[Int]
    var dofs: Int

    def __init__(out self):
        self.input = CaseInput()
        self.elements_state = ElementsState()
        self.materials_state = MaterialsState()
        self.patterns_state = PatternsState()
        self.analysis_state = AnalysisState()
        self.dimension = 0
        self.nodes = {}
        self.transforms = {}
        self.integrated_section_tags = Set[Int]()
        self.dofs = 0


def require_builder(condition: Bool) raises:
    if not condition:
        raise Error("unsupported builder state")
