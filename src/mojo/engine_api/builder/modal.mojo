from engine_api.builder.modal_planar import planar_modes
from engine_api.case_builder import CaseBuilder, require_builder
from engine_api.builder.analysis import finish_static_analysis
from engine_api.builder.model import finish
from engine_api.builder.patterns_state import SeriesDefinition
from solver.run_case.input_types import (
    AnalysisInput,
    SolverAttemptInput,
    StageInput,
    analysis_system_tag,
    numberer_tag,
)
from solver.run_case.main import run_case_input
from solver.generalized_eigen import has_full_gen_lapack
from solver.run_case.precheck import precheck_typed_case
from solver.run_case.session import SessionProgress
from strut_io import CaseSourceInfo
from tag_types import (
    AnalysisAlgorithmTag,
    AnalysisSystemTag,
    AnalysisTypeTag,
    ConstraintHandlerTag,
    NumbererTag,
)


def rocking_arpack_configured(self: CaseBuilder, arpack: Bool) -> Bool:
    return (
        arpack
        and analysis_system_tag(self.analysis_state.system) == AnalysisSystemTag.UmfPack
        and numberer_tag(self.analysis_state.numberer) == NumbererTag.RCM
        and self.input.analysis.constraints_tag == ConstraintHandlerTag.Transformation
    )


def configure_modal_solver(self: CaseBuilder, mut analysis: AnalysisInput, arpack: Bool):
    analysis.rocking_arpack = rocking_arpack_configured(self, arpack)
    if arpack and analysis_system_tag(self.analysis_state.system) == AnalysisSystemTag.BandGeneral:
        analysis.system = self.analysis_state.system
        analysis.system_tag = AnalysisSystemTag.BandGeneral
        analysis.numberer_tag = numberer_tag(self.analysis_state.numberer)
    elif analysis.full_gen_lapack:
        analysis.numberer_tag = numberer_tag(self.analysis_state.numberer)


def modal_stage(
    modes: Int, standard: Bool, largest: Bool, arpack: Bool, full_gen_lapack: Bool
) -> StageInput:
    var stage = StageInput()
    stage.analysis.type = "modal_eigen"
    stage.analysis.type_tag = AnalysisTypeTag.ModalEigen
    stage.analysis.num_modes = modes
    stage.analysis.standard_eigen = standard
    stage.analysis.largest_eigen = largest
    stage.analysis.arpack_selection = arpack
    stage.analysis.full_gen_lapack = full_gen_lapack
    stage.analysis.solver_chain_count = 1
    var attempt = SolverAttemptInput()
    attempt.algorithm = "Newton"
    attempt.algorithm_tag = AnalysisAlgorithmTag.Newton
    stage.analysis_solver_chain_pool.append(attempt)
    return stage^


def append_final_modal_stage(mut self: CaseBuilder):
    if len(self.input.stages) == 0 and self.analysis_state.eigen_modes > 0:
        var stage = modal_stage(
            self.analysis_state.eigen_modes,
            self.analysis_state.eigen_standard,
            self.analysis_state.eigen_largest,
            self.analysis_state.eigen_arpack,
            self.analysis_state.eigen_full_gen_lapack,
        )
        configure_modal_solver(self, stage.analysis, self.analysis_state.eigen_arpack)
        self.input.stages.append(stage^)


def solve_eigen(
    mut self: CaseBuilder,
    modes: Int,
    standard: Bool,
    largest: Bool,
    arpack: Bool = True,
    full_gen_lapack: Bool = False,
) raises -> List[Float64]:
    var use_engine = standard or self.dimension == 3 or (full_gen_lapack and has_full_gen_lapack())
    if self.input.analysis.tcl_static_plain_handler and len(self.input.stages) > 0:
        ref prior = self.input.stages[len(self.input.stages) - 1]
        use_engine = use_engine or len(prior.pattern.sp_constraints) > 0
    for element in self.input.elements:
        use_engine = (
            use_engine
            or (
                not largest
                and element.rho > 0.0
                and element.type
                in [
                    "elasticBeamColumn2d",
                    "dispBeamColumn2d",
                    "forceBeamColumn2d",
                    "truss",
                    "corotTruss",
                ]
            )
            or element.type
            in [
                "fourNodeQuad",
                "20NodeBrick",
                "nineNodeMixedQuad",
                "MEFI",
                "InertiaTruss",
                "elasticTubularJoint",
                "dispBeamColumnInt",
                "zeroLengthRocking",
                "RockingBC",
                "linearElasticSpring",
                "inerter",
                "FSIFluidElement2D",
                "FSIFluidBoundaryElement2D",
                "FSIInterfaceElement2D",
                "AC3D8",
                "ASI3D8",
                "AV3D4",
                "VS3D4",
                "Quad4FiberOverlay",
                "Brick8FiberOverlay",
            ]
            or (
                not largest
                and len(self.input.stages) > 0
                and (
                    element.type in ["forceBeamColumn2d", "dispBeamColumn2d"]
                    or element.geom_transf in ["PDelta", "Corotational"]
                )
            )
        )
    var values = engine_modes(
        self, modes, standard, largest, arpack, full_gen_lapack
    ) if use_engine else planar_modes(self, modes, largest, arpack)
    require_builder(len(values) == modes)
    self.analysis_state.eigen_modes = modes
    self.analysis_state.eigen_standard = standard
    self.analysis_state.eigen_largest = largest
    self.analysis_state.eigen_arpack = arpack
    self.analysis_state.eigen_full_gen_lapack = full_gen_lapack
    self.analysis_state.eigen_initialized_transient = not self.analysis_state.static_analysis
    return values^


def engine_modes(
    self: CaseBuilder,
    modes: Int,
    standard: Bool,
    largest: Bool,
    arpack: Bool,
    full_gen_lapack: Bool,
) raises -> List[Float64]:
    require_builder(len(self.nodes) > 0)
    var snapshot = CaseBuilder()
    snapshot.dimension = self.dimension
    snapshot.dofs = self.dofs
    snapshot.nodes = self.nodes.copy()
    snapshot.patterns_state.tags = self.patterns_state.tags.copy()
    for tag in snapshot.patterns_state.tags:
        ref series = self.patterns_state.series[tag]
        var times: Optional[List[Float64]] = None
        if series.times:
            times = series.times.value().copy()
        snapshot.patterns_state.series[tag] = SeriesDefinition(
            series.input, series.generated, series.values.copy(), times^
        )
    snapshot.analysis_state.steps = self.analysis_state.steps
    if snapshot.analysis_state.steps == 0:
        snapshot.analysis_state.steps = 1
    snapshot.input.analysis = self.input.analysis
    if not self.analysis_state.has_constraints:
        snapshot.input.analysis.constraints = "Transformation"
        snapshot.input.analysis.constraints_tag = ConstraintHandlerTag.Transformation
    snapshot.input.sections = self.input.sections.copy()
    snapshot.input.fiber_patches = self.input.fiber_patches.copy()
    snapshot.input.fiber_layers = self.input.fiber_layers.copy()
    snapshot.input.fibers = self.input.fibers.copy()
    snapshot.input.shell_layers = self.input.shell_layers.copy()
    snapshot.input.pimy_definitions = self.input.pimy_definitions.copy()
    snapshot.input.pdmy_definitions = self.input.pdmy_definitions.copy()
    snapshot.input.materials = self.input.materials.copy()
    snapshot.input.elements = self.input.elements.copy()
    snapshot.input.masses = self.input.masses.copy()
    snapshot.input.mp_constraints = self.input.mp_constraints.copy()
    snapshot.input.equation_constraints = self.input.equation_constraints.copy()
    snapshot.input.dampings = self.input.dampings.copy()
    snapshot.input.stages = self.input.stages.copy()
    var modal = modal_stage(modes, standard, largest, arpack, full_gen_lapack)
    modal.analysis.tcl_static_plain_handler = self.input.analysis.tcl_static_plain_handler
    configure_modal_solver(self, modal.analysis, arpack)
    snapshot.input.stages.append(modal^)
    finish_static_analysis(snapshot)
    var input = finish(snapshot, True)
    precheck_typed_case(input, False)
    var progress = SessionProgress(False)
    var values: List[Float64] = []
    try:
        run_case_input(
            input^,
            "",
            "",
            0,
            progress,
            CaseSourceInfo(),
            modal_query=Pointer(to=values).unsafe_origin_cast[MutUntrackedOrigin](),
        )
    except error:
        raise Error("unsupported eigen solve: " + String(error))
    return values^


def set_modal_damping(mut self: CaseBuilder, var ratios: List[Float64], include_matrix: Bool):
    if self.analysis_state.eigen_modes == 0:
        return
    if len(ratios) > self.analysis_state.eigen_modes:
        ratios.resize(self.analysis_state.eigen_modes, 0.0)
    self.analysis_state.modal_damping_matrix = include_matrix
    self.analysis_state.modal_damping = ratios^
    self.analysis_state.modal_damping_modes = self.analysis_state.eigen_modes
