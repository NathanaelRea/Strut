from std.collections import Set
from std.math import isfinite
from solver.run_case.input_types import (
    CaseInput,
    ElementInput,
    MaterialInput,
    ModelInput,
    NodalLoadInput,
    NodeInput,
    RecorderInput,
    SolverAttemptInput,
    StageInput,
    analysis_system_tag,
    element_type_tag,
    geom_transf_tag,
    numberer_tag,
)
from solver.time_series import TimeSeriesInput
from materials.uniaxial.core import UniMaterialDef
from tag_types import (
    AnalysisTypeTag,
    IntegratorTypeTag,
    RecorderTypeTag,
    TimeSeriesTypeTag,
    UniMaterialTypeTag,
)


def _require(condition: Bool) raises:
    if not condition:
        raise Error("unsupported static truss configuration")


struct CaseBuilder:
    var input: CaseInput
    var dimension: Int
    var nodes: Dict[Int, NodeInput]
    var fixed: Set[Int]
    var material_tags: Set[Int]
    var element_tags: Set[Int]
    var series: Int
    var step: Optional[Float64]
    var steps: Int
    var system: String
    var numberer: String
    var static_analysis: Bool
    var tolerance: Float64
    var max_iterations: Int

    def __init__(out self):
        self.input = CaseInput()
        self.dimension = 0
        self.nodes = {}
        self.fixed = Set[Int]()
        self.material_tags = Set[Int]()
        self.element_tags = Set[Int]()
        self.series = -1
        self.step = None
        self.steps = 0
        self.system = ""
        self.numberer = ""
        self.static_analysis = False
        self.tolerance = 1e-6
        self.max_iterations = 25

    def add_node(mut self, tag: Int, x: Float64, y: Float64) raises:
        _require(self.dimension == 2 and self.steps == 0 and tag not in self.nodes)
        _require(isfinite(x) and isfinite(y))
        var node = NodeInput(tag, x, y, 0.0, False)
        node.ndf = 2
        self.nodes[tag] = node

    def fix_node(mut self, tag: Int, x: Int, y: Int) raises:
        _require(tag in self.nodes and tag not in self.fixed and self.steps == 0)
        _require((x == 0 or x == 1) and (y == 0 or y == 1))
        var node = self.nodes[tag]
        node.constraint_count = x + y
        if x == 1:
            node.constraint_1 = 1
        if y == 1:
            if x == 1:
                node.constraint_2 = 2
            else:
                node.constraint_1 = 2
        self.nodes[tag] = node
        self.fixed.add(tag)

    def add_elastic_material(mut self, tag: Int, modulus: Float64) raises:
        var material = MaterialInput()
        material.id = tag
        material.type = "Elastic"
        material.E = modulus
        self.add_material(material)

    def add_elastic_pp_material(
        mut self, tag: Int, modulus: Float64, positive: Float64, negative: Float64, offset: Float64
    ) raises:
        _require(isfinite(positive) and isfinite(negative) and isfinite(offset) and modulus > 0)
        var material = MaterialInput()
        material.id = tag
        material.type = "ElasticPP"
        material.E = modulus
        material.direct_uniaxial_def = UniMaterialDef(
            UniMaterialTypeTag.ElasticPP, modulus, abs(positive), -abs(negative), offset
        )
        self.add_material(material)

    def add_material(mut self, material: MaterialInput) raises:
        _require(self.dimension == 2 and self.steps == 0 and material.id not in self.material_tags)
        _require(isfinite(material.E))
        self.input.materials.append(material)
        self.material_tags.add(material.id)

    def add_truss(mut self, tag: Int, a: Int, b: Int, area: Float64, material: Int) raises:
        _require(
            self.steps == 0 and tag not in self.element_tags and a in self.nodes and b in self.nodes
        )
        _require(material in self.material_tags and isfinite(area))
        var element = ElementInput()
        element.id = tag
        element.type = "truss"
        element.type_tag = element_type_tag(element.type)
        element.geom_tag = geom_transf_tag(element.geom_transf)
        element.node_count = 2
        element.node_1 = a
        element.node_2 = b
        element.area = area
        element.material = material
        self.input.elements.append(element^)
        self.element_tags.add(tag)

    def add_linear_series(mut self, tag: Int) raises:
        _require(self.series < 0 and tag >= 0 and self.steps == 0)
        var series = TimeSeriesInput()
        series.tag = tag
        series.type_tag = TimeSeriesTypeTag.Linear
        self.input.time_series.append(series)
        self.series = tag

    def add_plain_pattern(mut self, tag: Int, series: Int) raises:
        _require(
            tag >= 0
            and self.series >= 0
            and series == self.series
            and not self.input.pattern.has_pattern
            and self.steps == 0
        )
        self.input.pattern.has_pattern = True
        self.input.pattern.has_time_series = True
        self.input.pattern.time_series = series

    def add_load(mut self, node: Int, dof: Int, value: Float64) raises:
        _require(node in self.nodes and isfinite(value))
        if value != 0:
            self.input.loads.append(NodalLoadInput(node, dof, value))

    def add_node_recorder(mut self, output: String, nodes: List[Int], dofs: List[Int]) raises:
        for node in nodes:
            _require(node in self.nodes)
            var recorder = RecorderInput()
            recorder.type_tag = RecorderTypeTag.NodeDisplacement
            recorder.output = output
            recorder.node_offset = len(self.input.recorder_nodes_pool)
            recorder.node_count = 1
            self.input.recorder_nodes_pool.append(node)
            recorder.dof_offset = len(self.input.recorder_dofs_pool)
            recorder.dof_count = len(dofs)
            for dof in dofs:
                _require(dof == 1 or dof == 2)
                self.input.recorder_dofs_pool.append(dof)
            self.input.recorders.append(recorder)

    def add_element_force_recorder(mut self, output: String, element: Int) raises:
        _require(element in self.element_tags)
        var recorder = RecorderInput()
        recorder.type_tag = RecorderTypeTag.ElementForce
        recorder.output = output
        recorder.element_offset = len(self.input.recorder_elements_pool)
        recorder.element_count = 1
        self.input.recorder_elements_pool.append(element)
        self.input.recorders.append(recorder)

    def analyze(mut self, steps: Int) raises:
        _require(
            self.static_analysis
            and steps > 0
            and self.steps == 0
            and Bool(self.step)
            and self.input.pattern.has_pattern
        )
        _require(self.static_analysis and isfinite(self.step.value()))
        self.steps = steps

    def finish(mut self, compute_only: Bool) raises -> CaseInput:
        _require(
            self.steps > 0
            and self.system != ""
            and self.numberer != ""
            and len(self.input.elements) > 0
        )
        self.input.model = ModelInput(2, 2)
        self.input.analysis.type = "staged"
        self.input.analysis.type_tag = AnalysisTypeTag.Staged
        var attempt = SolverAttemptInput()
        attempt.algorithm = self.input.analysis.algorithm
        attempt.algorithm_tag = self.input.analysis.algorithm_tag
        self.input.analysis.solver_chain_count = 1
        self.input.analysis_solver_chain_pool.append(attempt)

        var stage = StageInput()
        stage.analysis.type = "static_nonlinear"
        stage.analysis.type_tag = AnalysisTypeTag.StaticNonlinear
        stage.analysis.steps = self.steps
        stage.analysis.system = self.system
        stage.analysis.system_tag = analysis_system_tag(self.system)
        stage.analysis.numberer_tag = numberer_tag(self.numberer)
        stage.analysis.integrator_type = "LoadControl"
        stage.analysis.integrator_tag = IntegratorTypeTag.LoadControl
        stage.analysis.integrator_step = self.step.value()
        stage.analysis.has_integrator_step = True
        stage.analysis.integrator_min_step = self.step.value()
        stage.analysis.integrator_max_step = self.step.value()
        stage.analysis.tol = self.tolerance
        stage.analysis.max_iters = self.max_iterations
        stage.analysis.solver_chain_count = 1
        attempt.tol = stage.analysis.tol
        attempt.max_iters = stage.analysis.max_iters
        stage.analysis_solver_chain_pool.append(attempt)
        stage.pattern = self.input.pattern
        stage.loads = self.input.loads.copy()
        self.input.stages.append(stage^)

        var ids = List[Int]()
        for tag in self.nodes.keys():
            ids.append(tag)
        sort(ids)
        for tag in ids:
            self.input.nodes.append(self.nodes[tag])
        if compute_only:
            self.input.recorders = []
            self.input.recorder_nodes_pool = []
            self.input.recorder_dofs_pool = []
            self.input.recorder_elements_pool = []
        var input = CaseInput()
        swap(input, self.input)
        return input^
