from solver.stochastic_process import StochasticDefinitions
from elements.pipe_kernel import PipeVector, PipeSectionData, PipeOptions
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
    var stochastic: StochasticDefinitions
    var analysis_state: AnalysisState
    var dimension: Int
    var nodes: Dict[Int, NodeInput]
    var stale_element_coordinates: Dict[Int, NodeInput]
    var node_bounds_original_coordinates: Dict[Int, NodeInput]
    var mass_indices: Dict[Tuple[Int, Int], Int]
    var transforms: Dict[Int, TransformInput]
    var integrated_section_tags: Set[Int]
    var pipe_materials: Dict[Int, List[PipeVector]]
    var pipe_options: Dict[Int, PipeOptions]
    var pipe_sections: Dict[Int, PipeSectionData]
    var next_mp_tag: Int
    var fixed_node_dofs: List[Tuple[Int, Int]]
    var mp_detached: Bool
    var dofs: Int

    @inline(.never)
    def __deinit__(deinit self):
        # Keep the builder's field cleanup in one function.
        pass

    def __init__(out self):
        self.input = CaseInput()
        self.elements_state = ElementsState()
        self.materials_state = MaterialsState()
        self.patterns_state = PatternsState()
        self.stochastic = StochasticDefinitions()
        self.analysis_state = AnalysisState()
        self.dimension = 0
        self.nodes = {}
        self.stale_element_coordinates = {}
        self.node_bounds_original_coordinates = {}
        self.mass_indices = {}
        self.transforms = {}
        self.integrated_section_tags = Set[Int]()
        self.pipe_materials = {}
        self.pipe_options = {}
        self.pipe_sections = {}
        self.next_mp_tag = 0
        self.fixed_node_dofs = []
        self.mp_detached = False
        self.dofs = 0


def require_builder(condition: Bool) raises:
    if not condition:
        raise Error("unsupported builder state")
